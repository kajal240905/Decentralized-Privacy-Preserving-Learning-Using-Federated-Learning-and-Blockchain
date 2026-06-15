import numpy as np
from phe import paillier

def generate_paillier_keys():
    """Hospitals ke liye Public aur Private keys generate karta hai."""
    public_key, private_key = paillier.generate_paillier_keypair(n_length=1024)
    print("🔑 Paillier Keypair Generated Successfully!")
    return public_key, private_key

def encrypt_weights(public_key, weights_dict):
    """
    Ek hospital ke weights (tensors) ko encrypted integers mein badalta hai.
    """
    encrypted_weights = {}
    print("🔒 Encrypting weights...")
    
    for name, param in weights_dict.items():
        # 1. Tensor ko flat numpy array mein badlo (kyunki phe tensors nahi samajhta)
        flattened = param.flatten().numpy().tolist()
        
        # 2. Har ek weight ko encrypt karo
        # Note: Paillier slow hota hai, isliye hum sample le rahe hain ya small weights
        encrypted_list = [public_key.encrypt(float(x)) for x in flattened]
        
        encrypted_weights[name] = encrypted_list
        
    print("✅ Encryption Complete.")
    return encrypted_weights

def decrypt_weights(private_key, encrypted_dict, original_shapes):
    """
    Encrypted weights ko wapas normal numbers mein badalta hai (Aggregation ke baad).
    """
    decrypted_weights = {}
    print("🔓 Decrypting weights...")
    
    for name, enc_list in encrypted_dict.items():
        # 1. Private key se decrypt karo
        decrypted_list = [private_key.decrypt(x) for x in enc_list]
        
        # 2. Wapas original shape mein badlo (jaise [16, 11])
        shape = original_shapes[name]
        decrypted_array = np.array(decrypted_list).reshape(shape)
        decrypted_weights[name] = decrypted_array
        
    print("✨ Decryption and Restoration Complete.")
    return decrypted_weights