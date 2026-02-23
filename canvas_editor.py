from flask import Flask, render_template, request, jsonify, send_file
import json
import os
from canvas_generator import CanvasGenerator
import base64
from PIL import Image
import io

app = Flask(__name__)

# Initialize canvas generator
generator = CanvasGenerator()

@app.route('/')
def index():
    """Render the canvas editor page"""
    return render_template('canvas_editor.html')

@app.route('/api/coordinates', methods=['GET'])
def get_coordinates():
    """Get current coordinates"""
    try:
        coord_file = request.args.get('file', 'canvas_coordinates.json')
        coordinates = generator.load_coordinates(coord_file)
        return jsonify(coordinates)
    except FileNotFoundError:
        return jsonify({'error': 'Coordinate file not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/coordinates', methods=['POST'])
def save_coordinates():
    """Save coordinates to file"""
    try:
        coord_file = request.args.get('file', 'canvas_coordinates.json')
        coordinates = request.json
        
        with open(coord_file, 'w') as f:
            json.dump(coordinates, f, indent=2)
        
        return jsonify({'success': True, 'message': 'Coordinates saved successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate_canvas', methods=['POST'])
def generate_canvas():
    """Generate canvas from coordinates"""
    try:
        data = request.json
        coordinates = data.get('coordinates')
        output_file = data.get('output_file', 'canvas_output.png')
        
        if not coordinates:
            return jsonify({'error': 'No coordinates provided'}), 400
        
        # Generate canvas
        generator.generate_canvas(coordinates, output_file)
        
        # Convert image to base64 for preview
        with open(output_file, 'rb') as img_file:
            img_data = base64.b64encode(img_file.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image_data': img_data,
            'output_file': output_file
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/add_symbol', methods=['POST'])
def add_symbol():
    """Add a new symbol"""
    try:
        data = request.json
        coord_file = data.get('file', 'canvas_coordinates.json')
        
        instance_id = generator.add_symbol(
            coord_file,
            data['class'],
            data['x'],
            data['y'],
            data.get('width', 100),
            data.get('height', 100),
            data.get('rotation', 0),
            data.get('scale', 1.0)
        )
        
        return jsonify({'success': True, 'instance_id': instance_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/update_symbol', methods=['POST'])
def update_symbol():
    """Update an existing symbol"""
    try:
        data = request.json
        coord_file = data.get('file', 'canvas_coordinates.json')
        
        success = generator.update_coordinate(
            coord_file,
            data['instance_id'],
            data.get('x'),
            data.get('y'),
            data.get('rotation'),
            data.get('scale')
        )
        
        if success:
            return jsonify({'success': True})
        else:
            return jsonify({'error': 'Symbol not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/remove_symbol', methods=['POST'])
def remove_symbol():
    """Remove a symbol"""
    try:
        data = request.json
        coord_file = data.get('file', 'canvas_coordinates.json')
        
        success = generator.remove_symbol(coord_file, data['instance_id'])
        
        if success:
            return jsonify({'success': True})
        else:
            return jsonify({'error': 'Symbol not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/classes')
def get_classes():
    """Get available classes"""
    return jsonify({'classes': generator.classes})

@app.route('/api/download/<filename>')
def download_file(filename):
    """Download generated files"""
    try:
        return send_file(filename, as_attachment=True)
    except FileNotFoundError:
        return jsonify({'error': 'File not found'}), 404

@app.route('/api/clear_canvas', methods=['POST'])
def clear_canvas():
    """Clear all symbols from canvas"""
    try:
        coord_file = request.args.get('file', 'canvas_coordinates.json')
        coordinates = generator.load_coordinates(coord_file)
        coordinates['symbols'] = []
        
        with open(coord_file, 'w') as f:
            json.dump(coordinates, f, indent=2)
        
        return jsonify({'success': True, 'message': 'Canvas cleared successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
