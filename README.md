# Sign Language Digit Recognition 🤟

Un système de reconnaissance de chiffres en langue des signes utilisant un réseau de neurones convolutif (CNN) avec TensorFlow/Keras.

## 📋 Description

Ce projet permet de reconnaître les chiffres de 0 à 9 en langue des signes à partir d'images de gestes de la main. Il comprend :

- **Modèle CNN** : Architecture de deep learning pour la classification d'images
- **Interface Web** : Application Flask avec upload d'images et capture webcam
- **Scripts d'entraînement** : Pipeline complet avec augmentation de données
- **Visualisations** : Graphiques de performance et matrices de confusion

## 🚀 Installation

1. **Cloner le projet** (si nécessaire)
```bash
cd /home/machideau/my_projects/sign
```

2. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

## 📊 Dataset

Le dataset contient 2062 images (64x64 pixels) réparties en 10 classes :
- **Classe 0-9** : Chiffres en langue des signes
- **Distribution** : ~205 images par classe (équilibré)
- **Format** : Images en niveaux de gris

## 🎯 Utilisation

### 1. Entraîner le modèle

```bash
python train.py
```

Cela va :
- Charger et prétraiter les données
- Entraîner le modèle CNN (50 epochs par défaut)
- Sauvegarder le meilleur modèle dans `models/`
- Générer des visualisations (courbes d'apprentissage, matrice de confusion)

**Résultats attendus** : >90% de précision sur le test set

### 2. Tester le modèle

```bash
python predict.py
```

Affiche des prédictions sur des échantillons aléatoires du dataset avec visualisation.

### 3. Lancer l'interface web

```bash
python app.py
```

Puis ouvrir : http://localhost:5000

L'interface permet de :
- **Upload d'images** : Glisser-déposer ou sélectionner une image
- **Capture webcam** : Prendre une photo en temps réel
- **Voir les résultats** : Chiffre prédit + scores de confiance

## 🏗️ Architecture du Modèle

```
Input (64x64x1)
    ↓
Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.4)
    ↓
Flatten → Dense(256) → BatchNorm → Dropout(0.5)
    ↓
Dense(128) → BatchNorm → Dropout(0.5)
    ↓
Dense(10, softmax)
```

**Caractéristiques** :
- Batch Normalization pour stabiliser l'entraînement
- Dropout pour éviter le surapprentissage
- Data augmentation (rotation, zoom, shift)

## 📁 Structure du Projet

```
sign/
├── data/
│   ├── X.npy                    # Images du dataset
│   └── Y.npy                    # Labels (one-hot encoded)
├── models/
│   ├── sign_language_model.h5   # Modèle entraîné
│   ├── best_model.h5            # Meilleur modèle (checkpoint)
│   └── metrics.json             # Métriques d'évaluation
├── templates/
│   └── index.html               # Interface web
├── static/
│   ├── style.css                # Styles CSS
│   └── script.js                # JavaScript
├── model.py                     # Architecture du modèle
├── train.py                     # Script d'entraînement
├── predict.py                   # Script de prédiction
├── app.py                       # Application Flask
├── requirements.txt             # Dépendances
└── README.md                    # Ce fichier
```

## 🎨 Interface Web

L'interface web offre une expérience moderne avec :
- **Design premium** : Dégradés, glassmorphism, animations fluides
- **Mode sombre** : Interface élégante et confortable
- **Responsive** : Adapté mobile et desktop
- **Temps réel** : Prédictions instantanées

## 📈 Résultats

Après l'entraînement, vous obtiendrez :
- **training_history.png** : Courbes d'accuracy et loss
- **confusion_matrix.png** : Matrice de confusion
- **metrics.json** : Métriques détaillées

## 🔧 Configuration

Paramètres modifiables dans `train.py` :
- `epochs` : Nombre d'époques (défaut: 50)
- `batch_size` : Taille des batches (défaut: 32)
- `validation_split` : Proportion de validation (défaut: 0.15)

## 🤝 Contribution

Pour améliorer le modèle :
1. Augmenter le dataset
2. Ajuster l'architecture (plus de couches, différents filtres)
3. Tester d'autres optimiseurs (SGD, RMSprop)
4. Implémenter du transfer learning

## 📝 Licence

Projet éducatif - Libre d'utilisation

## 👨‍💻 Auteur

Créé avec ❤️ pour la reconnaissance de langue des signes
