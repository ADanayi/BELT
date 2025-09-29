# benchmark_template.py
import numpy as np
import time
from tflite_runtime.interpreter import Interpreter

# Initialize interpreter
interpreter = Interpreter(model_path='model.tflite')
interpreter.allocate_tensors()

# Get input details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Prepare input data
input_shape = input_details[0]['shape']
input_data = np.array(np.random.random_sample(input_shape), dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], input_data)

# Run benchmark
num_runs = 1000
start_time = time.time()
for _ in range(num_runs):
    interpreter.invoke()
end_time = time.time()

# Calculate and print results
avg_time = (end_time - start_time) * 1000 / num_runs
print(f"Average inference time: {avg_time:.2f} ms")