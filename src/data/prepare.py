import os

def prepare_data():
    input_file_path = 'data/input.txt'
    if not os.path.exists(input_file_path):
        print(f"Error: {input_file_path} not found.")
        return

    with open(input_file_path, 'r', encoding='utf-8') as f:
        data = f.read()

    n = len(data)
    train_data = data[:int(n*0.9)]
    val_data = data[int(n*0.9):]

    # In a real scenario, we might save these to separate files
    print(f"Data prepared: {len(data)} characters total.")
    print(f"Train set: {len(train_data)} characters")
    print(f"Val set: {len(val_data)} characters")

if __name__ == "__main__":
    prepare_data()
