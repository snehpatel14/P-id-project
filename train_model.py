import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pickle

class PIDSymbolDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def split_dataset(image_paths, labels, test_size=0.2, val_size=0.2, random_seed=42):
    """Split dataset into train, validation, and test sets"""
    random.seed(random_seed)
    
    # Create list of indices and shuffle
    indices = list(range(len(image_paths)))
    random.shuffle(indices)
    
    # Calculate split sizes
    total_size = len(indices)
    test_size_abs = int(total_size * test_size)
    val_size_abs = int(total_size * val_size)
    train_size_abs = total_size - test_size_abs - val_size_abs
    
    # Split indices
    test_indices = indices[:test_size_abs]
    val_indices = indices[test_size_abs:test_size_abs + val_size_abs]
    train_indices = indices[test_size_abs + val_size_abs:]
    
    # Create splits
    X_train = [image_paths[i] for i in train_indices]
    y_train = [labels[i] for i in train_indices]
    
    X_val = [image_paths[i] for i in val_indices]
    y_val = [labels[i] for i in val_indices]
    
    X_test = [image_paths[i] for i in test_indices]
    y_test = [labels[i] for i in test_indices]
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def calculate_accuracy(predictions, labels):
    """Calculate accuracy"""
    correct = (predictions == labels).sum().item()
    total = len(labels)
    return 100 * correct / total

def create_confusion_matrix(predictions, labels, classes):
    """Create confusion matrix"""
    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    
    for pred, label in zip(predictions, labels):
        cm[label][pred] += 1
    
    return cm

def print_classification_report(cm, classes):
    """Print classification report"""
    print("\nClassification Report:")
    print("-" * 60)
    
    # Calculate metrics
    for i, class_name in enumerate(classes):
        tp = cm[i][i]
        fp = cm[:, i].sum() - tp
        fn = cm[i].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{class_name:20} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
    
    # Overall accuracy
    accuracy = np.diag(cm).sum() / cm.sum()
    print("-" * 60)
    print(f"Overall Accuracy: {accuracy:.3f}")

def prepare_dataset(data_dir):
    """Prepare dataset from augmented images directory"""
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    
    image_paths = []
    labels = []
    
    for class_name in classes:
        class_dir = os.path.join(data_dir, class_name)
        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(class_dir, img_name))
                labels.append(class_to_idx[class_name])
    
    return image_paths, labels, classes, class_to_idx

def create_model(num_classes):
    """Create MobileNetV2 model for feature extraction"""
    model = models.mobilenet_v2(pretrained=True)
    
    # Freeze all layers except the final classifier
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Replace the final classifier
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    
    return model

def train_model(model, train_loader, val_loader, num_epochs=20, learning_rate=0.001):
    """Train the MobileNetV2 model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    best_val_acc = 0.0
    best_model_state = None
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch_idx, (images, labels) in enumerate(train_pbar):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            train_pbar.set_postfix({'Loss': f'{train_loss/(batch_idx+1):.4f}'})
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        # Calculate metrics
        train_loss_avg = train_loss / len(train_loader)
        val_loss_avg = val_loss / len(val_loader)
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        
        train_losses.append(train_loss_avg)
        val_losses.append(val_loss_avg)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {train_loss_avg:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss_avg:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        scheduler.step()
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    return model, train_losses, val_losses, train_accs, val_accs

def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    ax2.plot(train_accs, label='Train Accuracy')
    ax2.plot(val_accs, label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()

def evaluate_model(model, test_loader, classes):
    """Evaluate model and generate classification report"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Create confusion matrix
    cm = create_confusion_matrix(all_predictions, all_labels, classes)
    
    # Print classification report
    print_classification_report(cm, classes)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    plt.close()

def main():
    # Configuration
    data_dir = 'dataset/augmented'
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.001
    test_size = 0.2
    val_size = 0.2
    
    # Data transformations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Prepare dataset
    print("Preparing dataset...")
    image_paths, labels, classes, class_to_idx = prepare_dataset(data_dir)
    print(f"Found {len(classes)} classes: {classes}")
    print(f"Total images: {len(image_paths)}")
    
    # Split dataset
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        image_paths, labels, test_size=test_size, val_size=val_size
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create datasets
    train_dataset = PIDSymbolDataset(X_train, y_train, train_transform)
    val_dataset = PIDSymbolDataset(X_val, y_val, val_test_transform)
    test_dataset = PIDSymbolDataset(X_test, y_test, val_test_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    print("Creating MobileNetV2 model...")
    model = create_model(len(classes))
    
    # Train model
    print("Training model...")
    model, train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, num_epochs, learning_rate
    )
    
    # Plot training history
    plot_training_history(train_losses, val_losses, train_accs, val_accs)
    
    # Evaluate model
    print("Evaluating model...")
    evaluate_model(model, test_loader, classes)
    
    # Save model and metadata
    torch.save(model.state_dict(), 'mobilenetv2_pid_model.pth')
    
    metadata = {
        'classes': classes,
        'class_to_idx': class_to_idx,
        'input_size': (224, 224),
        'normalize_mean': [0.485, 0.456, 0.406],
        'normalize_std': [0.229, 0.224, 0.225]
    }
    
    with open('model_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    
    print("Training completed! Model saved as 'mobilenetv2_pid_model.pth'")
    print(f"Best validation accuracy: {max(val_accs):.2f}%")

if __name__ == "__main__":
    main()
