from preprocessing.clean_data import clean_cardio_data
from preprocessing.partition_clients import partition_data
from main_federated import run_federated_round


def run_cardio_pbfl(num_clients=5, epochs=5):
	print("Preparing cardio dataset...")
	clean_cardio_data()
	partition_data(num_clients=num_clients)

	print("Starting federated learning (leader-free mode)...")
	return run_federated_round(
		epochs=max(epochs, 12),
		key_bits=512,
		fast_encrypt=True,
		max_items_per_tensor=300,
		pos_weight_value=None,
		pred_threshold=0.50,
		min_recall_for_threshold=0.70,
		min_accuracy_for_threshold=0.70,
		use_blockchain=False,
		client_selection_mode='all',
	)


if __name__ == '__main__':
	run_cardio_pbfl(num_clients=5, epochs=5)
