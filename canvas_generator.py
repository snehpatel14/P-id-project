import os
import json
import random
from PIL import Image, ImageDraw
import numpy as np

class CanvasGenerator:
    def __init__(self, dataset_dir='dataset/augmented', canvas_width=1200, canvas_height=800):
        self.dataset_dir = dataset_dir
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.classes = self._get_classes()
        self.symbol_images = self._load_symbol_images()
        
    def _get_classes(self):
        """Get list of available classes"""
        return sorted([d for d in os.listdir(self.dataset_dir) 
                      if os.path.isdir(os.path.join(self.dataset_dir, d))])
    
    def _load_symbol_images(self):
        """Load sample images for each class"""
        symbol_images = {}
        for class_name in self.classes:
            class_dir = os.path.join(self.dataset_dir, class_name)
            images = [f for f in os.listdir(class_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if images:
                # Load first image as sample
                img_path = os.path.join(class_dir, images[0])
                symbol_images[class_name] = Image.open(img_path).convert('RGBA')
        return symbol_images
    
    def create_coordinate_file(self, output_file='canvas_coordinates.json'):
        """Create a sample coordinate file with random placements"""
        coordinates = {
            "canvas_info": {
                "width": self.canvas_width,
                "height": self.canvas_height,
                "background_color": "#FFFFFF"
            },
            "symbols": []
        }
        
        # Generate random placements for each class
        for class_name in self.classes:
            # Create 2-3 instances of each class
            num_instances = random.randint(2, 3)
            
            for i in range(num_instances):
                # Get symbol size
                if class_name in self.symbol_images:
                    symbol_img = self.symbol_images[class_name]
                    symbol_width, symbol_height = symbol_img.size
                    
                    # Random position (ensure symbol fits on canvas)
                    x = random.randint(0, max(0, self.canvas_width - symbol_width))
                    y = random.randint(0, max(0, self.canvas_height - symbol_height))
                    
                    coordinates["symbols"].append({
                        "class": class_name,
                        "x": x,
                        "y": y,
                        "width": symbol_width,
                        "height": symbol_height,
                        "rotation": 0,
                        "scale": 1.0,
                        "instance_id": f"{class_name}_{i+1}"
                    })
        
        # Save to file
        with open(output_file, 'w') as f:
            json.dump(coordinates, f, indent=2)
        
        print(f"Coordinate file created: {output_file}")
        print(f"Total symbols placed: {len(coordinates['symbols'])}")
        
        return coordinates
    
    def load_coordinates(self, coord_file='canvas_coordinates.json'):
        """Load coordinates from JSON file"""
        if not os.path.exists(coord_file):
            raise FileNotFoundError(f"Coordinate file not found: {coord_file}")
        
        with open(coord_file, 'r') as f:
            coordinates = json.load(f)
        
        return coordinates
    
    def generate_canvas(self, coordinates, output_file='canvas_output.png'):
        """Generate canvas PNG with symbols placed at specified coordinates"""
        try:
            # Create canvas
            canvas = Image.new('RGB', (self.canvas_width, self.canvas_height), 
                              color=coordinates['canvas_info']['background_color'])
            
            # Draw grid (optional, for reference)
            draw = ImageDraw.Draw(canvas)
            grid_color = '#E0E0E0'
            grid_spacing = 50
            
            # Draw vertical lines
            for x in range(0, self.canvas_width, grid_spacing):
                draw.line([(x, 0), (x, self.canvas_height)], fill=grid_color, width=1)
            
            # Draw horizontal lines
            for y in range(0, self.canvas_height, grid_spacing):
                draw.line([(0, y), (self.canvas_width, y)], fill=grid_color, width=1)
            
            # Place symbols
            for symbol_info in coordinates['symbols']:
                class_name = symbol_info['class']
                x = int(symbol_info.get('x', 0) or 0)
                y = int(symbol_info.get('y', 0) or 0)
                width = int(symbol_info.get('width', 100) or 100)
                height = int(symbol_info.get('height', 100) or 100)
                rotation = int(symbol_info.get('rotation', 0) or 0)
                scale = float(symbol_info.get('scale', 1.0) or 1.0)
                
                # Skip if position is invalid
                if x is None or y is None:
                    print(f"Skipping {symbol_info.get('instance_id', 'unknown')} - invalid position")
                    continue
                
                if class_name in self.symbol_images:
                    # Load and resize symbol
                    symbol_img = self.symbol_images[class_name].copy()
                    
                    # Apply scaling
                    if scale != 1.0:
                        new_width = int(width * scale)
                        new_height = int(height * scale)
                        symbol_img = symbol_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    else:
                        symbol_img = symbol_img.resize((width, height), Image.Resampling.LANCZOS)
                    
                    # Apply rotation
                    if rotation != 0:
                        symbol_img = symbol_img.rotate(rotation, expand=True)
                    
                    # Paste symbol on canvas
                    canvas.paste(symbol_img, (x, y), symbol_img)
                    
                    # Draw label
                    label = f"{class_name}_{symbol_info.get('instance_id', '').split('_')[-1]}"
                    try:
                        bbox = draw.textbbox((0, 0), label)
                        text_width = bbox[2] - bbox[0]
                        text_height = bbox[3] - bbox[1]
                    except:
                        # Fallback for text bbox calculation
                        text_width = len(label) * 6
                        text_height = 12
                        
                    # Background for text
                    draw.rectangle([x, y - text_height - 5, x + text_width + 4, y - 1], 
                                 fill='white', outline='black')
                    draw.text((x + 2, y - text_height - 3), label, fill='black')
            
            # Save canvas
            canvas.save(output_file, 'PNG')
            print(f"Canvas generated: {output_file}")
            
            return output_file
        except Exception as e:
            print(f"Error generating canvas: {str(e)}")
            raise e
    
    def update_coordinate(self, coord_file, instance_id, new_x=None, new_y=None, 
                         new_rotation=None, new_scale=None):
        """Update specific coordinate in the JSON file"""
        coordinates = self.load_coordinates(coord_file)
        
        for symbol in coordinates['symbols']:
            if symbol['instance_id'] == instance_id:
                if new_x is not None:
                    symbol['x'] = new_x
                if new_y is not None:
                    symbol['y'] = new_y
                if new_rotation is not None:
                    symbol['rotation'] = new_rotation
                if new_scale is not None:
                    symbol['scale'] = new_scale
                
                # Save updated coordinates
                with open(coord_file, 'w') as f:
                    json.dump(coordinates, f, indent=2)
                
                print(f"Updated {instance_id}: x={symbol['x']}, y={symbol['y']}, "
                      f"rotation={symbol['rotation']}, scale={symbol['scale']}")
                return True
        
        print(f"Instance {instance_id} not found")
        return False
    
    def add_symbol(self, coord_file, class_name, x, y, width=100, height=100, 
                   rotation=0, scale=1.0):
        """Add a new symbol to the coordinate file"""
        coordinates = self.load_coordinates(coord_file)
        
        # Generate unique instance ID
        existing_ids = [s['instance_id'] for s in coordinates['symbols'] 
                        if s['class'] == class_name]
        instance_num = len(existing_ids) + 1
        instance_id = f"{class_name}_{instance_num}"
        
        new_symbol = {
            "class": class_name,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "rotation": rotation,
            "scale": scale,
            "instance_id": instance_id
        }
        
        coordinates['symbols'].append(new_symbol)
        
        # Save updated coordinates
        with open(coord_file, 'w') as f:
            json.dump(coordinates, f, indent=2)
        
        print(f"Added {instance_id} at ({x}, {y})")
        return instance_id
    
    def remove_symbol(self, coord_file, instance_id):
        """Remove a symbol from the coordinate file"""
        coordinates = self.load_coordinates(coord_file)
        
        original_count = len(coordinates['symbols'])
        coordinates['symbols'] = [s for s in coordinates['symbols'] 
                                 if s['instance_id'] != instance_id]
        
        if len(coordinates['symbols']) < original_count:
            with open(coord_file, 'w') as f:
                json.dump(coordinates, f, indent=2)
            print(f"Removed {instance_id}")
            return True
        else:
            print(f"Instance {instance_id} not found")
            return False
    
    def get_symbol_info(self, coord_file, instance_id):
        """Get information about a specific symbol"""
        coordinates = self.load_coordinates(coord_file)
        
        for symbol in coordinates['symbols']:
            if symbol['instance_id'] == instance_id:
                return symbol
        
        return None
    
    def list_all_symbols(self, coord_file):
        """List all symbols in the coordinate file"""
        coordinates = self.load_coordinates(coord_file)
        
        print(f"\nSymbols in {coord_file}:")
        print("-" * 80)
        for symbol in coordinates['symbols']:
            print(f"ID: {symbol['instance_id']:<20} Class: {symbol['class']:<20} "
                  f"Position: ({symbol['x']:<4}, {symbol['y']:<4}) "
                  f"Size: {symbol['width']}x{symbol['height']} "
                  f"Rotation: {symbol['rotation']}° Scale: {symbol['scale']}")
        print("-" * 80)
        print(f"Total symbols: {len(coordinates['symbols'])}")

def main():
    # Initialize canvas generator
    generator = CanvasGenerator()
    
    # Create sample coordinate file
    print("Creating sample coordinate file...")
    coordinates = generator.create_coordinate_file()
    
    # Generate canvas from coordinates
    print("\nGenerating canvas...")
    generator.generate_canvas(coordinates)
    
    # List all symbols
    generator.list_all_symbols('canvas_coordinates.json')
    
    # Example of updating a coordinate
    print("\nExample: Updating symbol position...")
    generator.update_coordinate('canvas_coordinates.json', 'boiler_1', new_x=100, new_y=100)
    
    # Regenerate canvas with updated coordinates
    print("\nRegenerating canvas with updated coordinates...")
    updated_coordinates = generator.load_coordinates()
    generator.generate_canvas(updated_coordinates, 'canvas_updated.png')
    
    print("\nCanvas generation complete!")
    print("Files created:")
    print("- canvas_coordinates.json (coordinate definitions)")
    print("- canvas_output.png (generated canvas)")
    print("- canvas_updated.png (updated canvas)")

if __name__ == "__main__":
    main()
