import hashlib
import time
import random
import numpy as np
from cryptography.fernet import Fernet


def BlockChain(data, layer1_nodes=4, layer2_groups=3, group_size=4, f=1):
    data_np = np.array(data)

    # --------- Security Layer ----------
    key = Fernet.generate_key()
    cipher = Fernet(key)

    # encrypt bytes (preserve structure)
    data_bytes = data_np.tobytes()
    encrypted_data = cipher.encrypt(data_bytes)

    # hash
    timestamp = time.time()
    block_string = encrypted_data + str(timestamp).encode()
    block_hash = hashlib.sha256(block_string).hexdigest()

    # --------- PoA Authority Nodes ----------
    authorities = [f"A{i}" for i in range(layer1_nodes)]
    primary = authorities[0]

    # --------- Layer-1 Consensus ----------
    layer1_votes = {node: True for node in authorities}
    layer1_consensus = sum(layer1_votes.values()) >= (layer1_nodes - f)

    if not layer1_consensus:
        return {"status": "Rejected at Layer-1", "data": data_np}

    # --------- Layer-2 Groups ----------
    groups = {g: [f"G{g}_{i}" for i in range(group_size)] for g in range(layer2_groups)}
    group_results = {}

    for gid, nodes in groups.items():
        votes = {node: (random.random() > 0.1) for node in nodes}
        group_results[gid] = sum(votes.values()) >= (len(nodes) - f)

    # --------- Final Consensus ----------
    final_votes = sum(group_results.values())
    final_consensus = final_votes >= (layer2_groups - f)

    if final_consensus:
        # decrypt to return exact original data
        decrypted_bytes = cipher.decrypt(encrypted_data)
        recovered_data = np.frombuffer(decrypted_bytes, dtype=data_np.dtype).reshape(data_np.shape)

        return {
            "status": "SECURED & CONFIRMED (DLBFT + PoA)",
            "data": recovered_data,
            "secure_data": encrypted_data,
            "hash": block_hash,
            "timestamp": timestamp,
            "key": key
        }
    else:
        return {"status": "Rejected at Layer-2", "data": data_np}
