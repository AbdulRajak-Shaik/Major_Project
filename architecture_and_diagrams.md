# Project Diagrams & Architecture

## System Architecture Diagram Description
The system consists of three main layers:
1. **Edge Layer (Hospitals):** Contains Hospital A, B, and C edge nodes. Each node maintains its own local dataset (e.g., `client_1_data.csv`), trains a local Machine Learning model (Logistic Regression), and acts as a Flower FL Client.
2. **Network Layer:** Handles the secure transmission of model parameters (weights and biases) between the Edge Layer and the Cloud Layer. No raw data is sent.
3. **Cloud/Server Layer:** Houses the FL Aggregation Server which uses the Federated Averaging (FedAvg) algorithm to combine local models into a single global model. It also hosts the Flask web application and the central SQLite/MySQL database for monitoring and dashboards.

## DFD Level 0 (Context Diagram)
- **Entities:** Admin, Doctor, Hospital User, FL Server.
- **Process:** Privacy-Preserving Healthcare Prediction System (0.0).
- **Data Flows:**
  - Admin -> System: Views stats, triggers FL round.
  - Doctor -> System: Inputs patient vitals -> Receives Prediction.
  - Hospital User -> System: Uploads local dataset, initiates local training.
  - FL Server <-> System: Exchanges Model Weights.

## DFD Level 1
- **Process 1.0 (Authentication):** Validates User Credentials against DB.
- **Process 2.0 (Local Training - Edge):** Hospital User triggers training on Local Data. Outputs Model Weights.
- **Process 3.0 (Federated Aggregation):** Server aggregates weights from Hospitals 1, 2, 3 using FedAvg to produce Global Weights.
- **Process 4.0 (Prediction):** Doctor inputs vitals. System uses Global Model to predict risk and outputs Probability.

## ER Diagram Description
- **Users Table:** `id` (PK), `username`, `password`, `role`.
- **Hospitals Table:** `id` (PK), `name`, `location`, `user_id` (FK to Users).
- **Patients Table:** `id` (PK), vitals (`age`, `sex`, `cp`...), `hospital_id` (FK to Hospitals).
- **Predictions Table:** `id` (PK), `risk_level`, `probability`, `doctor_id` (FK to Users), `patient_id` (FK to Patients).
- **Federated Rounds Table:** `id` (PK), `round_number`, `global_accuracy`.
- **Training Logs Table:** `id` (PK), `local_accuracy`, `loss`, `hospital_id` (FK to Hospitals), `round_id` (FK to Federated Rounds).

## UML Use Case Diagram Description
- **Actors:** Admin, Doctor, Hospital User, Federated Server.
- **Use Cases for Admin:** Login, View Global Dashboard, Trigger FL Round.
- **Use Cases for Hospital User:** Login, Upload Dataset, Train Local Model, View Local Metrics.
- **Use Cases for Doctor:** Login, Input Patient Data, View Prediction Result.
- **Use Cases for Federated Server:** Receive Local Weights, Perform FedAvg, Distribute Global Model.
