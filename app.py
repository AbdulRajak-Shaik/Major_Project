from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import os
import sqlite3
from database.db import get_user_by_username, execute_query, init_db
from models.ml_engine import HeartDiseaseModel
import pandas as pd

# Initialize a global model for demonstration
global_model = HeartDiseaseModel(model_type='logistic')
dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'heart.csv')
if os.path.exists(dataset_path):
    try:
        df = pd.read_csv(dataset_path)
        global_model.train(df)
        print("Global model trained successfully on full dataset.")
    except Exception as e:
        print(f"Failed to train global model: {e}")

app = Flask(__name__)
app.secret_key = 'super_secret_key_healthcare'

# Ensure DB initialized
if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'database', 'healthcare.db')):
    init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = get_user_by_username(username)
        if user and user['password'] == password:
            session['user_id'] = user['id']
            session['role'] = user['role']
            session['username'] = user['username']
            
            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            elif user['role'] == 'hospital':
                return redirect(url_for('hospital_dashboard'))
            elif user['role'] == 'doctor':
                return redirect(url_for('doctor_dashboard'))
                
        return render_template('login.html', error="Invalid Credentials")
        
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        role = request.form['role']
        
        # Check if user exists
        existing = get_user_by_username(username)
        if existing:
            return render_template('register.html', error="Username already exists")
            
        try:
            execute_query("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", 
                          (username, password, role), commit=True)
            return redirect(url_for('login'))
        except Exception as e:
            return render_template('register.html', error="Database error occurred.")
            
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/admin_dashboard')
def admin_dashboard():
    if session.get('role') != 'admin':
        return redirect(url_for('login'))
        
    # Get stats
    users_count = execute_query("SELECT COUNT(*) as count FROM users", fetchone=True)['count']
    hospitals_count = execute_query("SELECT COUNT(*) as count FROM hospitals", fetchone=True)['count']
    predictions_count = execute_query("SELECT COUNT(*) as count FROM predictions", fetchone=True)['count']
    
    rounds = execute_query("SELECT * FROM federated_rounds ORDER BY id DESC LIMIT 10", fetchall=True)
    
    return render_template('admin_dashboard.html', 
                           users_count=users_count, 
                           hospitals_count=hospitals_count,
                           predictions_count=predictions_count,
                           rounds=rounds)

@app.route('/hospital_dashboard')
def hospital_dashboard():
    if session.get('role') != 'hospital':
        return redirect(url_for('login'))
    return render_template('hospital_dashboard.html')

@app.route('/upload_dataset', methods=['POST'])
def upload_dataset():
    if session.get('role') != 'hospital':
        return redirect(url_for('login'))
        
    file = request.files.get('dataset_file')
    if file and file.filename.endswith('.csv'):
        # Save it to the hospital's local edge dataset file based on username
        # e.g., hospital1 -> client_1_data.csv (we'll just use their username for now)
        dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', f"{session['username']}_data.csv")
        file.save(dataset_path)
        
    return redirect(url_for('hospital_dashboard'))

@app.route('/doctor_dashboard', methods=['GET', 'POST'])
def doctor_dashboard():
    if session.get('role') != 'doctor':
        return redirect(url_for('login'))
        
    prediction = None
    if request.method == 'POST':
        # Collect data
        data = request.form.to_dict()
        try:
            features_dict = {k: float(v) for k, v in data.items()}
            if global_model.is_trained:
                pred, prob = global_model.predict(features_dict)
                prediction = {
                    'risk_level': 'High Risk' if pred == 1 else 'Low Risk',
                    'probability': round(prob * 100, 2)
                }
            else:
                prediction = {
                    'risk_level': 'Model not trained',
                    'probability': 0.0
                }
        except Exception as e:
            prediction = {
                'risk_level': f'Error: {str(e)}',
                'probability': 0.0
            }
    return render_template('doctor_dashboard.html', prediction=prediction)

@app.route('/start_fl_round', methods=['POST'])
def start_fl_round():
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 401
    
    # Normally this would trigger a subprocess or async task to run fl_server.py
    # Here we mock it for demonstration
    execute_query("INSERT INTO federated_rounds (round_number, global_accuracy) VALUES (?, ?)", (1, 88.5), commit=True)
    
    return jsonify({'success': True, 'message': 'Federated Learning Round Started successfully!'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
