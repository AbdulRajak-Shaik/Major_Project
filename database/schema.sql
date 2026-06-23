CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    role TEXT NOT NULL -- 'admin', 'hospital', 'doctor'
);

CREATE TABLE IF NOT EXISTS hospitals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    name TEXT NOT NULL,
    location TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hospital_id INTEGER,
    age INTEGER,
    sex INTEGER,
    cp INTEGER,
    trestbps INTEGER,
    chol INTEGER,
    fbs INTEGER,
    restecg INTEGER,
    thalach INTEGER,
    exang INTEGER,
    oldpeak REAL,
    slope INTEGER,
    ca INTEGER,
    thal INTEGER,
    FOREIGN KEY(hospital_id) REFERENCES hospitals(id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id INTEGER,
    patient_id INTEGER,
    risk_level TEXT,
    probability REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(doctor_id) REFERENCES users(id),
    FOREIGN KEY(patient_id) REFERENCES patients(id)
);

CREATE TABLE IF NOT EXISTS federated_rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    round_number INTEGER,
    global_accuracy REAL,
    precision REAL,
    recall REAL,
    f1_score REAL,
    loss REAL,
    training_time REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS training_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hospital_id INTEGER,
    round_id INTEGER,
    local_accuracy REAL,
    loss REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(hospital_id) REFERENCES hospitals(id),
    FOREIGN KEY(round_id) REFERENCES federated_rounds(id)
);

-- Insert default admin
INSERT OR IGNORE INTO users (username, password, role) VALUES ('admin', 'admin123', 'admin');
-- Insert default hospitals
INSERT OR IGNORE INTO users (username, password, role) VALUES ('hospital1', 'hosp123', 'hospital');
INSERT OR IGNORE INTO users (username, password, role) VALUES ('hospital2', 'hosp123', 'hospital');
INSERT OR IGNORE INTO users (username, password, role) VALUES ('hospital3', 'hosp123', 'hospital');
-- Insert default doctor
INSERT OR IGNORE INTO users (username, password, role) VALUES ('doctor1', 'doc123', 'doctor');
