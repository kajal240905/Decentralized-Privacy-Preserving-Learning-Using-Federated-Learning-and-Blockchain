import numpy as np
from phe import paillier

def generate_paillier_keys(n_length=1024):
    """Hospitals ke liye Public aur Private keys generate karta hai."""
    public_key, private_key = paillier.generate_paillier_keypair(n_length=n_length)
    print("🔑 Paillier Keypair Generated Successfully!")
    return public_key, private_key

def encrypt_weights(public_key, weights_dict, fast_mode=True, max_items_per_tensor=300, round_decimals=4):
    """
    Ek hospital ke weights (tensors) ko encrypted integers mein badalta hai.
    """
    encrypted_weights = {}
    print("🔒 Encrypting weights...")
    
    for name, param in weights_dict.items():
        flattened = param.detach().cpu().numpy().flatten()
        original_len = int(flattened.shape[0])

        if fast_mode and original_len > max_items_per_tensor:
            sample_idx = np.linspace(0, original_len - 1, max_items_per_tensor, dtype=int)
            values = flattened[sample_idx]
            sampled = True
        else:
            sample_idx = np.arange(original_len, dtype=int)
            values = flattened
            sampled = False

        if round_decimals is not None:
            values = np.round(values.astype(float), decimals=round_decimals)

        encrypted_list = [public_key.encrypt(float(x)) for x in values.tolist()]

        encrypted_weights[name] = {
            'encrypted': encrypted_list,
            'sampled_indices': sample_idx.tolist(),
            'original_length': original_len,
            'sampled': sampled,
        }
        
    print("✅ Encryption Complete.")
    return encrypted_weights

def decrypt_weights(private_key, encrypted_dict, original_shapes):
    """
    Encrypted weights ko wapas normal numbers mein badalta hai (Aggregation ke baad).
    """
    decrypted_weights = {}
    print("🔓 Decrypting weights...")
    
    for name, item in encrypted_dict.items():
        if isinstance(item, dict) and 'encrypted' in item:
            enc_list = item['encrypted']
        else:
            enc_list = item

        decrypted_list = [private_key.decrypt(x) for x in enc_list]

        shape = original_shapes[name]
        total_len = int(np.prod(shape))

        if isinstance(item, dict) and item.get('sampled', False):
            restored = np.zeros(total_len, dtype=float)
            idx = np.array(item['sampled_indices'], dtype=int)
            restored[idx] = np.array(decrypted_list, dtype=float)
            decrypted_array = restored.reshape(shape)
        else:
            decrypted_array = np.array(decrypted_list).reshape(shape)

        decrypted_weights[name] = decrypted_array
        
    print("✨ Decryption and Restoration Complete.")
    return decrypted_weights