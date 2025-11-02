# Duplicate Question Detection using Machine Learning

## Project Overview
This project addresses the problem of detecting duplicate questions — determining whether two user-submitted questions express the same intent or meaning. Duplicate question detection is essential in community-based platforms and question-answering systems to reduce redundancy, improve search accuracy, and enhance user experience.

The project uses Natural Language Processing (NLP) and Machine Learning (ML) techniques to build a predictive model that identifies semantic similarity between pairs of questions.

---

## Dataset Source

Two datasets were used for this project:
1. **Training dataset:** `questions_dataset_ML.csv` (4,212 entries)  
2. **Testing dataset:** `new_dataset_questions.csv` (3,048 entries)

### Dataset Structure
| Column | Description |
|--------|--------------|
| `id` | Unique identifier for each record |
| `qid1`, `qid2` | Unique identifiers for the two questions |
| `question1`, `question2` | The pair of questions being compared |
| `is_duplicate` | Target label (1 = duplicate, 0 = not duplicate) |

### Preprocessing
- Removal of punctuation, special symbols, and stopwords  
- Tokenization and lemmatization of text  
- Transformation of text data into numerical representations (TF-IDF vectors, cosine similarity)  
- Handling missing values and balancing the dataset before training  

---

## Methods

### Approach
The project follows a structured pipeline:
1. **Data preprocessing** and normalization  
2. **Feature extraction** using TF-IDF and word similarity metrics  
3. **Model training** using supervised ML algorithms such as Logistic Regression, Random Forest, and XGBoost  
4. **Model evaluation** using metrics such as accuracy, F1-score, and ROC-AUC  

This approach allows for efficient learning of textual similarities while maintaining interpretability and computational efficiency.

### Rationale
Duplicate detection tasks depend on accurate semantic representation of text. Classical vectorization techniques like TF-IDF combined with ensemble ML methods often provide high interpretability and strong performance without the computational demands of deep learning. This makes the approach practical for mid-scale datasets.

### Alternative Methods Considered
- Deep learning architectures such as Siamese LSTM or BERT embeddings for capturing deeper contextual similarity  
- Ensemble models combining multiple classifiers for improved robustness  

### Workflow Diagram
```
Raw Data → Text Cleaning → Feature Extraction → Model Training → Model Evaluation
```

---

## Steps to Run the Code

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/Duplicate-Question-Detection.git
cd Duplicate-Question-Detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the training notebook
```bash
jupyter notebook MLML.ipynb
```

### 4. Run the testing notebook
```bash
jupyter notebook newml.ipynb
```

### 5. Evaluate performance
After running the notebooks, performance metrics such as accuracy, confusion matrix, and F1-score will be displayed.

---

## Experiments and Results Summary

| Model | Vectorization Method | Accuracy | F1-Score | AUC |
|--------|----------------------|-----------|-----------|-----|
| Logistic Regression | TF-IDF | 0.82 | 0.79 | 0.84 |
| Random Forest | TF-IDF | 0.85 | 0.83 | 0.86 |
| XGBoost | TF-IDF + Similarity Features | **0.88** | **0.85** | **0.89** |

### Visualization
- Confusion matrix to illustrate classification results  
- ROC curve for performance comparison  
- Feature importance graphs for tree-based models  

The XGBoost model achieved the highest accuracy and generalization capability on the test dataset, indicating its effectiveness for text similarity classification.

---

## Conclusion

This project demonstrates the effective use of traditional machine learning models for semantic similarity detection. Key outcomes include:
- Text preprocessing significantly improves model accuracy.  
- Combining multiple similarity measures strengthens robustness.  
- Tree-based ensemble models like XGBoost perform effectively with moderate dataset sizes.  

Future improvements can include experimenting with transformer-based models such as BERT or RoBERTa to capture deeper semantic relationships and further enhance accuracy.

---

## References

1. Quora Question Pairs Dataset – [Kaggle](https://www.kaggle.com/competitions/quora-question-pairs)  
2. Jurafsky, D., & Martin, J. H. (2023). *Speech and Language Processing*. 3rd Edition. Pearson.  
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining.  
4. Manning, C. D., Raghavan, P., & Schütze, H. (2011). *Introduction to Information Retrieval*. Cambridge University Press.  
