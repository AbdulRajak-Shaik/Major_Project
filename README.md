# Federated Learning with Edge Computing for Privacy-Preserving Heart Disease Prediction

## Project Overview
This project simulates a privacy-preserving smart healthcare system using Federated Learning (via `flwr`) and Edge Computing. Multiple hospital edge nodes collaboratively train a heart disease prediction model without ever sharing raw patient data with the central server.

## Features
- **Federated Learning:** Edge nodes train locally and only share model weights.
- **Edge Computing Simulation:** Localized data storage and processing.
- **Flask Web Application:** Interactive dashboards for Admins, Hospitals, and Doctors.
- **Role-Based Access:** Distinct interfaces based on user type.
- **SQLite Database:** Stores user credentials and federated round logs (can be upgraded to MySQL).

## Setup Instructions

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download and Partition Dataset:**
   ```bash
   python dataset/data_loader.py
   ```
   *This fetches the UCI Heart Disease dataset and splits it into 3 parts for the simulated hospitals.*

3. **Initialize Database:**
   ```bash
   python database/db.py
   ```

4. **Run the Flask Application:**
   ```bash
   python app.py
   ```

## Federated Learning Simulation
To run the full FL simulation, you need 4 terminal windows:

**Terminal 1 (Server):**
```bash
python server/fl_server.py
```

**Terminal 2 (Client 1):**
```bash
python edge/edge_client.py 1
```

**Terminal 3 (Client 2):**
```bash
python edge/edge_client.py 2
```

**Terminal 4 (Client 3):**
```bash
python edge/edge_client.py 3
```

## Default Logins
- **Admin**: `admin` / `admin123`
- **Hospital**: `hospital1` / `hosp123`
- **Doctor**: `doctor1` / `doc123`

*Note: You may need to insert the hospital and doctor users directly into your SQLite DB as they are not seeded by default other than the admin.*
