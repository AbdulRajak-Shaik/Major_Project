import subprocess
import time
import os
import sys

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    server_script = os.path.join(base_dir, 'federated', 'server.py')
    client_script = os.path.join(base_dir, 'edge', 'edge_node.py')

    print("Starting server...")
    server_process = subprocess.Popen([sys.executable, server_script])
    time.sleep(3)  # Wait for server to initialize

    print("Starting clients...")
    client_processes = []
    for i in range(1, 4):
        p = subprocess.Popen([sys.executable, client_script, str(i)])
        client_processes.append(p)

    # Wait for clients to finish
    for p in client_processes:
        p.wait()

    # The server might need to be terminated if it doesn't auto-shutdown after num_rounds
    # Flwr server usually shuts down after rounds finish if configured.
    server_process.wait()
    print("Federated Learning Round Complete.")

if __name__ == "__main__":
    main()
