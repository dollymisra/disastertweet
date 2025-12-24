#!/usr/bin/env python
# coding: utf-8

# # Disaster Tweet Classification

# ## PART 1. Data Exploration and Preparation

# ### 1.Load Dataset

# In[28]:


import pandas as pd

# Load dataset
df = pd.read_csv("twitter_disaster.csv")

# Preview data
df.head()


# ### 2. Dataset Structure (info, shape)

# In[27]:


# Dataset shape
print("Dataset Shape:", df.shape)

# Dataset information
df.info()


# ### 3.Exploratory Data Analysis (EDA)

# #### 3.1 Class Distribution Chart

# In[29]:


import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='target', data=df)
plt.title("Class Distribution: Disaster vs Non-Disaster Tweets")
plt.xlabel("Target Class")
plt.ylabel("Number of Tweets")
plt.show()


# #### Insight:The plot shows the distribution of disaster vs non-disaster tweets in the dataset. It appears that one class (likely non-disaster) significantly outnumbers the other, indicating class imbalance.

# #### 3.2 Top Disaster Keywords Chart

# In[30]:


import re
from collections import Counter

disaster_words = []

for text in df[df['target'] == 1]['text']:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    disaster_words.extend(text.split())

word_freq = Counter(disaster_words).most_common(15)

word_df = pd.DataFrame(word_freq, columns=['Word', 'Frequency'])

sns.barplot(x='Frequency', y='Word', data=word_df)
plt.title("Top Keywords in Disaster Tweets")
plt.show()


# #### Insight:The bar plot highlights the most frequent words appearing in disaster-related tweets. These keywords reflect common themes and events associated with disasters, helping identify patterns in the dataset.

# ### 4. Text Cleaning

# In[31]:


import string

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#', '', text)
    text = re.sub(f"[{string.punctuation}]", '', text)
    text = re.sub(r'\d+', '', text)
    return text.strip()

df['clean_text'] = df['text'].apply(clean_text)

df[['text', 'clean_text']].head()


# #### Insight: Here, we are transforming the tweets into a simpler and cleaner form of language. For example, messy text with links, hashtags, mentions, punctuation, and numbers is converted into plain, lowercase words that are easier for analysis or machine learning models to understand.

# ### 5. Tweet Length Distribution Chart

# In[32]:


df['tweet_length'] = df['clean_text'].apply(len)

sns.histplot(df['tweet_length'], bins=30, kde=True)
plt.title("Tweet Length Distribution After Cleaning")
plt.xlabel("Tweet Length")
plt.ylabel("Frequency")
plt.show()


# #### Insight: The histogram shows the distribution of tweet lengths after cleaning. Most tweets are relatively short, with a few longer ones, indicating variability in message size even after removing noise like links and punctuation.

# ### 6. Tokenization

# In[33]:


# Simple tokenization using split
df['tokens'] = df['clean_text'].apply(lambda x: x.split())

df[['clean_text', 'tokens']].head()


# #### Insight: Here, each cleaned tweet is broken down into individual words (tokens) using simple space-based splitting. This tokens column makes it easier to analyze word patterns or build models that work with sequences of words.

# ### 7. Label Encoding

# In[34]:


# Target already numeric (0/1)
df['target'].value_counts()


# #### Insight: The value_counts() shows the number of tweets in each class (0 = non-disaster, 1 = disaster). This helps us understand the dataset balance and confirms that the target is already encoded numerically.

# ### 8.Train-Test Split

# In[35]:


from sklearn.model_selection import train_test_split

X = df['clean_text']
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Size:", X_train.shape)
print("Testing Size:", X_test.shape)


# #### Insight: The dataset is split into training and testing sets with an 80-20 ratio. Stratifying by y ensures that both sets maintain the same proportion of disaster and non-disaster tweets, preserving class balance.
# 

# ## PART 2: FEATURE ENGINEERING & MODEL SELECTION

# ### 9. Feature Engineering

# #### 9.1 TF-IDF Features (Core NLP Feature)

# In[36]:


from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF Train Shape:", X_train_tfidf.shape)


# #### Insight: The TfidfVectorizer converts the cleaned tweets into numerical features based on word importance, using unigrams and bigrams while ignoring common English stopwords. The resulting TF-IDF matrix has 5,000 features, suitable for training machine learning models.

# #### 9.2 Sentiment Analysis Feature

# In[37]:


get_ipython().system('pip install textblob')


# In[38]:


from textblob import TextBlob

def get_sentiment(text):
    return TextBlob(text).sentiment.polarity

df['sentiment'] = df['clean_text'].apply(get_sentiment)

df[['clean_text', 'sentiment']].head()


# #### Insight: Here, we are analyzing the sentiment of each cleaned tweet using TextBlob. The sentiment column assigns a polarity score ranging from -1 (very negative) to 1 (very positive), giving us insight into whether a tweet expresses a positive, neutral, or negative tone.

# #### 9.3 Additional Engineered Features

# In[39]:


df['tweet_length'] = df['clean_text'].apply(len)
df['has_hashtag'] = df['text'].apply(lambda x: 1 if '#' in x else 0)
df['has_mention'] = df['text'].apply(lambda x: 1 if '@' in x else 0)

df[['tweet_length', 'has_hashtag', 'has_mention']].head()


# #### Insight: Here, we are creating additional features from the tweets:
# #### tweet_length: the number of characters in the cleaned tweet.
# #### has_hashtag: indicates whether the original tweet contains a hashtag.
# #### has_mention: indicates whether the original tweet contains a mention (@).
# #### These features can help capture structural patterns in the tweets.

# #### 9.4 Combine All Features

# In[40]:


from scipy.sparse import hstack

extra_features = df.loc[X_train.index, ['tweet_length', 'has_hashtag', 'has_mention', 'sentiment']]
extra_features_test = df.loc[X_test.index, ['tweet_length', 'has_hashtag', 'has_mention', 'sentiment']]

X_train_final = hstack([X_train_tfidf, extra_features])
X_test_final = hstack([X_test_tfidf, extra_features_test])


# #### Insight: Here, we are combining the TF-IDF text features with additional numerical features (tweet_length, has_hashtag, has_mention, and sentiment). The hstack function creates a final feature matrix for training and testing, allowing the model to leverage both textual and structural information from the tweets.

# ### 10. Model Selection & Training

# #### 10.1 Logistic Regression

# In[42]:


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_final, y_train)

y_pred_lr = lr.predict(X_test_final)

print("Logistic Regression Results")
print(classification_report(y_test, y_pred_lr))


# #### Insight: This code trains a Logistic Regression model on the combined TF-IDF and extra features, then evaluates its performance on the test set. The classification_report provides precision, recall, F1-score, and support for both disaster and non-disaster classes, helping assess how well the model distinguishes between them.

# #### 10.2 Random Forest Classifier

# In[43]:


from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train_final, y_train)
y_pred_rf = rf.predict(X_test_final)

print("Random Forest Results")
print(classification_report(y_test, y_pred_rf))


# #### Insight: Here, we are training a Random Forest classifier with 200 trees on the combined TF-IDF and additional features. After fitting the model, we evaluate its performance on the test set using a classification report, which provides precision, recall, F1-score, and support for both disaster and non-disaster tweets. This helps us understand how accurately the model can identify each class.

# 
# 
# ### 11.Cross-Validation

# In[44]:


from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    lr,
    X_train_final,
    y_train,
    cv=5,
    scoring='f1'
)

print("Cross-Validation F1 Score:", cv_scores.mean())


# #### Insight: Here, we are performing 5-fold cross-validation on the Logistic Regression model using the training data. The cross_val_score computes the F1 score for each fold, and taking the mean gives an overall estimate of the model’s ability to balance precision and recall across different subsets of the data.

# ### 12. Hyperparameter Tuning (Grid Search)

# In[45]:


from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10],
    'penalty': ['l2']
}

grid = GridSearchCV(
    LogisticRegression(max_iter=1000),
    param_grid,
    cv=5,
    scoring='f1'
)

grid.fit(X_train_final, y_train)

print("Best Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)


# #### Insight: Here, we are tuning the hyperparameters of the Logistic Regression model using GridSearchCV. The search tests different values of the regularization parameter C with L2 penalty across 5-fold cross-validation. The output shows the best combination of parameters and the corresponding F1 score, helping optimize the model’s performance.

# ## PART 3: MODEL EVALUATION & VALIDATION

# ### 13. Model Evaluation Metrics

# #### 13.1 Accuracy, Precision, Recall, F1-Score

# In[46]:


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# In[47]:


def evaluate_model(name, y_true, y_pred):
    print(f"\n{name} Performance")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1 Score :", f1_score(y_true, y_pred))


# #### Insight: This function is used to evaluate the performance of a classification model. By providing the model name, true labels, and predicted labels, it prints key metrics—accuracy, precision, recall, and F1 score—giving a clear and comprehensive summary of how well the model performs.

# In[48]:


evaluate_model("Logistic Regression", y_test, y_pred_lr)
evaluate_model("Random Forest", y_test, y_pred_rf)


# #### Insight: Here, we are using the evaluate_model function to assess and compare the performance of our two models. It prints the accuracy, precision, recall, and F1 score for both Logistic Regression and Random Forest, providing a clear view of how well each model identifies disaster and non-disaster tweets.

# ### 14. Confusion Matrix Visualization

# #### Logistic Regression

# In[49]:


from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm_lr = confusion_matrix(y_test, y_pred_lr)

sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix – Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# #### Insight: This code visualizes the confusion matrix for the Logistic Regression model. The heatmap shows the number of true positives, true negatives, false positives, and false negatives, providing a clear picture of how well the model predicts disaster and non-disaster tweets.

# #### Random Forest

# In[50]:


cm_rf = confusion_matrix(y_test, y_pred_rf)

sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix – Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# #### Insight: This code visualizes the confusion matrix for the Random Forest model. The heatmap displays the counts of true positives, true negatives, false positives, and false negatives, helping us understand how accurately the model predicts disaster and non-disaster tweets.

# ### 15. ROC Curve (Receiver Operating Characteristic)

# In[51]:


from sklearn.metrics import roc_curve, auc


# In[52]:


y_prob_lr = lr.predict_proba(X_test_final)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_prob_lr)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {roc_auc:.2f})")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()


# #### Insight: This code plots the ROC curve for the Logistic Regression model. It shows the trade-off between the true positive rate and false positive rate at different threshold levels, while the AUC (Area Under the Curve) provides a single measure of the model’s overall ability to distinguish between disaster and non-disaster tweets.

# ### 16. Precision-Recall Curve (Important for Imbalanced Data)

# In[53]:


from sklearn.metrics import precision_recall_curve


# In[54]:


precision, recall, _ = precision_recall_curve(y_test, y_prob_lr)

plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve – Logistic Regression")
plt.show()


# #### Insight: This code plots the Precision-Recall curve for the Logistic Regression model. The curve illustrates the trade-off between precision and recall at different threshold levels, helping evaluate the model’s performance, especially for imbalanced datasets like disaster vs non-disaster tweets.

# ### 17. Model Comparison Summary

# In[55]:


results = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest'],
    'F1 Score': [
        f1_score(y_test, y_pred_lr),
        f1_score(y_test, y_pred_rf)
    ]
})

results


# #### Insight: This code creates a summary table comparing the F1 scores of the two models. It provides a clear and concise view of which model—Logistic Regression or Random Forest—performs better in balancing precision and recall for disaster tweet classification.

# ### 18. Model Validation (Generalization Check)

# #### Cross-Validation Performance

# In[56]:


from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    lr,
    X_train_final,
    y_train,
    cv=5,
    scoring='f1'
)

print("Cross-Validation F1:", cv_scores.mean())


# #### Insight:Here, we are performing 5-fold cross-validation on the Logistic Regression model using the training data. The mean F1 score across the folds provides a robust estimate of the model’s ability to balance precision and recall on unseen data.

# ### 19. Overfitting / Underfitting Check

# In[57]:


train_score = lr.score(X_train_final, y_train)
test_score = lr.score(X_test_final, y_test)

print("Training Accuracy:", train_score)
print("Testing Accuracy :", test_score)


# #### Insight: Here, we are calculating the accuracy of the Logistic Regression model on both the training and testing sets. Comparing these scores helps check for overfitting—if the training accuracy is much higher than the testing accuracy, the model may not generalize well to unseen data.

# ### 20. Robustness Test (Unseen Tweets)

# In[58]:


sample_tweets = [
    "Earthquake reported in Nepal, buildings collapsed",
    "My phone battery died, this is a disaster",
    "Flood water rising rapidly in Bihar",
    "This exam is a total disaster"
]

for tweet in sample_tweets:
    print(tweet, "➡", predict_tweet(tweet))


# #### Insight: Here, we are testing the trained model on new sample tweets. Each tweet is passed through the predict_tweet function, which likely applies the same preprocessing and feature extraction steps as the training data, and then predicts whether the tweet is disaster-related (1) or not (0). This demonstrates how the model performs on real-world examples.

# ### 21. Save Final Model for Deployment

# In[59]:


import pickle

with open("disaster_tweet_model.pkl", "wb") as f:
    pickle.dump({
        "model": lr,           # final selected model
        "vectorizer": tfidf    # fitted TF-IDF vectorizer
    }, f)

print("Final model saved as disaster_tweet_model.pkl")


# #### Insight: This code saves the trained Logistic Regression model and the fitted TF-IDF vectorizer into a pickle file named disaster_tweet_model.pkl. This allows you to load the model later for predictions on new tweets without retraining, ensuring reproducibility and easy deployment.

# In[ ]:




