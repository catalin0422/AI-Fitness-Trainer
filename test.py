import mediapipe as mp
import tensorflow as tf
import ml_dtypes

print("--- System Check ---")
try:
    # Test MediaPipe (The Eye)
    test_mp = mp.solutions.holistic.Holistic()
    print(f"✅ MediaPipe: {mp.__version__} is WORKING")

    # Test TensorFlow (The Brain)
    test_tf = tf.constant([1.0, 2.0])
    print(f"✅ TensorFlow: {tf.__version__} is WORKING")

    # Test the conflicting math library
    print(f"✅ ml-dtypes: {ml_dtypes.__version__} is LOADED")

except Exception as e:
    print(f"❌ Error detected: {e}")