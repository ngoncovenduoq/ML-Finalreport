import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

#Tải và chuẩn bị dữ liệu
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

#Chuẩn hóa dữ liệu
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

plt.figure(figsize=(6, 6))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_train[i].reshape(28, 28), cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')
plt.show()

#Xây dựng mô hình CNN
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model.summary()

#Biên dịch và huấn luyện mô hình
#Adam optimizer và hàm mất mát cross-entropy
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

#Huấn luyện với 5 epochs
history = model.fit(X_train, y_train, 
                    epochs=5, 
                    batch_size=128, 
                    validation_split=0.1)


#Đánh giá mô hình trên tập kiểm tra
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nĐộ chính xác trên tập kiểm tra: {test_acc:.4f}")


#Biểu đồ loss và accuracy
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Biểu đồ Loss theo Epoch")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Biểu đồ Accuracy theo Epoch")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.show()


#Dự đoán trên tập kiểm tra
import numpy as np

predictions = model.predict(X_test)

#Hiển thị 9 ảnh cùng với dự đoán và nhãn thật
plt.figure(figsize=(8, 8))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"Dự đoán: {np.argmax(predictions[i])}\nNhãn thật: {y_test[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()
