# Movie Review Sentiment Analysis: Comparative Machine Learning Approaches

A comprehensive sentiment analysis project comparing traditional machine learning models with deep learning approaches for binary classification of movie review snippets from the Cornell Sentence Polarity Dataset.

## Project Overview

This project implements a complete natural language processing pipeline to classify movie reviews as positive or negative, comparing the performance of conventional supervised learning algorithms against neural network architectures. The analysis demonstrates proficiency in text preprocessing, feature engineering, model optimization, and performance evaluation.

## Dataset

**Cornell Sentence Polarity Dataset v1.0**
- 10,662 movie review snippets (5,331 positive, 5,331 negative)
- Binary sentiment classification task
- Balanced class distribution for unbiased model training

## Methodology

### 1. Text Preprocessing and Feature Engineering
- **Tokenization**: Converting raw text into processable tokens using NLTK
- **Stopword Removal**: Filtering common words to reduce noise and dimensionality
- **Lemmatization**: Normalizing words to their base forms for consistent representation
- **TF-IDF Vectorization**: Generating N-gram features (unigrams and bigrams) to capture semantic patterns
- **Feature Space**: Resulting sparse matrix representation optimized for machine learning algorithms

### 2. Model Development and Training

**Conventional Machine Learning Models:**
- **Random Forest Classifier**
  - Ensemble learning approach with multiple decision trees
  - Hyperparameter tuning via grid search (n_estimators, max_depth)
  - Robust to overfitting through bootstrap aggregation
  
- **XGBoost Classifier**
  - Gradient boosting framework optimized for speed and performance
  - Advanced regularization techniques to prevent overfitting
  - Hyperparameter optimization (learning_rate, max_depth, n_estimators)

**Deep Learning Model:**
- **Fully Connected Neural Network**
  - Multi-layer perceptron architecture implemented in TensorFlow/Keras
  - Dense layers with dropout regularization
  - Binary cross-entropy loss function
  - Adam optimizer with learning rate tuning
  - Early stopping to prevent overfitting
  - Grid search for optimal architecture (layer sizes, dropout rates, learning rates)

### 3. Model Evaluation

Comprehensive performance assessment using:
- **Classification Metrics**: Precision, Recall, F1-Score for both classes
- **ROC Analysis**: Receiver Operating Characteristic curves for all models
- **AUC Scores**: Area Under Curve comparison for model discrimination capability
- **Confusion Matrices**: Detailed error analysis for each classifier

## Technologies and Libraries

**Programming Language:**
- Python 3.12

**Machine Learning & Deep Learning:**
- scikit-learn (model development, evaluation, and preprocessing)
- XGBoost (gradient boosting implementation)
- TensorFlow/Keras (neural network architecture)

**Natural Language Processing:**
- NLTK (tokenization, stopword removal, lemmatization)

**Data Analysis & Visualization:**
- NumPy (numerical computations)
- pandas (data manipulation)
- Matplotlib (performance visualization)

## Key Findings

The project demonstrates the comparative effectiveness of different machine learning approaches for sentiment analysis, with particular attention to:
- Trade-offs between model complexity and interpretability
- Performance differences between ensemble methods and deep learning
- Impact of feature engineering on classification accuracy
- Computational efficiency considerations for production deployment

## Project Structure

```
├── Final_Project_RTL.ipynb    # Main analysis notebook
├── rt-polarity.neg             # Negative sentiment reviews
├── rt-polarity.pos             # Positive sentiment reviews
└── README.md                   # Project documentation
```

## Results

All three models achieved strong performance on the sentiment classification task, with detailed metrics available in the notebook. The comparative analysis provides insights into model selection for text classification problems based on accuracy, interpretability, and computational requirements.

## Academic Context

This project was completed as part of the Big Data and AI for Business curriculum in the Master of Science in Business Analytics program, demonstrating practical application of machine learning techniques to real-world NLP problems.

## Skills Demonstrated

- Natural Language Processing and text analytics
- Machine learning model development and optimization
- Deep learning architecture design and implementation
- Hyperparameter tuning and cross-validation
- Model evaluation and performance comparison
- Python programming for data science
- Technical documentation and reproducible research

## Author

R. Tyler Lee

## License

This project was created for academic purposes as part of graduate coursework.
