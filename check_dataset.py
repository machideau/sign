import numpy as np
import matplotlib.pyplot as plt

# Load dataset
X = np.load('data/X.npy')
Y = np.load('data/Y.npy')

print(f'X shape: {X.shape}')
print(f'Y shape: {Y.shape}')
print(f'\nY is one-hot encoded with {Y.shape[1]} classes')

# Convert one-hot to labels
labels = np.argmax(Y, axis=1)
print(f'\nFirst 20 labels: {labels[:20]}')

# Label distribution
unique, counts = np.unique(labels, return_counts=True)
print(f'\nLabel distribution:')
for label, count in zip(unique, counts):
    print(f'  Class {label}: {count} samples ({count/len(labels)*100:.1f}%)')

# Visualize some samples from each class
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Sample Images from Each Class', fontsize=16)

for i in range(10):
    # Find first image of this class
    idx = np.where(labels == i)[0]
    if len(idx) > 0:
        ax = axes[i // 5, i % 5]
        ax.imshow(X[idx[0]], cmap='gray')
        ax.set_title(f'Class {i}\n({counts[i]} samples)')
        ax.axis('off')

plt.tight_layout()
plt.savefig('dataset_overview.png', dpi=150, bbox_inches='tight')
print('\nDataset visualization saved to dataset_overview.png')
