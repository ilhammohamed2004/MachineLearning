import pandas as pd  # Provides data structures and data analysis tools (e.g., DataFrame)
import numpy as np  # Package for scientific computing with Python (e.g., array operations)
import matplotlib.pyplot as plt  # Plotting library for creating static, interactive, and animated visualizations in Python
import seaborn as sns  # Data visualization library based on matplotlib; provides a high-level interface for drawing attractive statistical graphics
from sklearn.model_selection import train_test_split, GridSearchCV  # train_test_split: Splits arrays or matrices into random train and test subsets; GridSearchCV: Exhaustive search over specified parameter values for an estimator
from sklearn.preprocessing import StandardScaler  # Standardize features by removing the mean and scaling to unit variance
from sklearn.impute import SimpleImputer  # Imputation transformer for completing missing values using various strategies
from sklearn.svm import SVC  # Support Vector Machine classifier from the scikit-learn library
from sklearn.ensemble import RandomForestClassifier  # A meta estimator that fits a number of decision tree classifiers on various sub-samples of the dataset and uses averaging to improve predictive accuracy and control over-fitting
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_score, recall_score, f1_score  # Metrics to evaluate the accuracy and performance of classification models
from sklearn.pipeline import Pipeline  # Sequentially apply a list of transforms and a final estimator; chaining estimators together
from sklearn.compose import ColumnTransformer  # Applies transformers to columns of an array or pandas DataFrame
# Load and prepare data
data = pd.read_csv('./Datasets/diabetes.csv')
numerical_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

# Visualization of dataset  
fig, axs = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
axs = axs.flatten()
for i, col_name in enumerate(numerical_cols):
    sns.histplot(data[col_name], kde=True, ax=axs[i])
    axs[i].set_title(col_name)
plt.tight_layout()
plt.show()
# Replace zeros in specific columns with NaNs for imputation
columns_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'BMI']
for col in columns_to_impute:
    data[col] = data[col].replace(0, np.nan)

# Define the imputer
imputer = SimpleImputer(strategy='median')

# Perform imputation on the dataset
data[numerical_cols] = imputer.fit_transform(data[numerical_cols])
# Convert the imputed data back to a DataFrame for easier visualization
data_imputed_df = pd.DataFrame(data[numerical_cols], columns=numerical_cols)

# Visualization of imputed data
plt.figure(figsize=(15, 10))
for i, col in enumerate(data_imputed_df.columns):
    plt.subplot(3, 3, i+1)  # Adjust the grid dimensions to fit all your subplots
    sns.histplot(data_imputed_df[col], kde=True)
    plt.title(f'Distribution of {col} after Imputation')
plt.tight_layout()
plt.show()

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_imputed_df)
data_scaled_df = pd.DataFrame(data_scaled, columns=numerical_cols)
# Split data
X = data.drop('Outcome', axis=1)
y = data['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# SVM Model setup with a linear kernel
svm_model = SVC(kernel='linear', random_state=42)
svm_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', svm_model)])
# Define a range of hyperparameters for the SVM
param_grid = {
    'model__C': [0.1, 1, 10]  # Regularization parameter
}

# Create a GridSearchCV object, adjusted for only the C parameter
grid_search = GridSearchCV(svm_pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
# Fit the GridSearchCV object to the training data
grid_search.fit(X_train, y_train)

# Get the best estimator
best_svm = grid_search.best_estimator_
# Predictions with the best found parameters
y_pred_best = best_svm.predict(X_test)

# Evaluation with the best found parameters
print("Best parameters found: ", grid_search.best_params_)
print(classification_report(y_test, y_pred_best))
print("Accuracy:", accuracy_score(y_test, y_pred_best))
print("Precision:", precision_score(y_test, y_pred_best))
print("Recall:", recall_score(y_test, y_pred_best))
print("F1 Score:", f1_score(y_test, y_pred_best))

# Confusion Matrix Visualization with the best found parameters
conf_mat_best = confusion_matrix(y_test, y_pred_best)
sns.heatmap(conf_mat_best, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix with Best Parameters')
plt.show()
# RandomForest Model setup within a pipeline
random_forest_model = RandomForestClassifier(random_state=42)
rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', random_forest_model)])
# Define a grid of hyperparameters for tuning
param_grid_rf = {
    'model__n_estimators': [100, 200],  # Number of trees in the forest
    'model__max_depth': [None, 10, 20],  # Maximum depth of the trees
    'model__min_samples_split': [2, 5]  # Minimum number of samples required to split a node
   }
# Create a GridSearchCV object for RandomForest, including hyperparameter tuning
grid_search_rf = GridSearchCV(estimator=rf_pipeline, param_grid=param_grid_rf, cv=5, scoring='accuracy', n_jobs=-1)

# Fit the GridSearchCV object to the training data
grid_search_rf.fit(X_train, y_train)

# Get the best estimator
best_rf_model = grid_search_rf.best_estimator_

# Making predictions with the best found parameters
y_pred_rf = best_rf_model.predict(X_test)

# Evaluation with the best found parameters
print("Best parameters found: ", grid_search_rf.best_params_)
print(classification_report(y_test, y_pred_rf))
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1 Score:", f1_score(y_test, y_pred_rf))

# Confusion Matrix Visualization for RandomForest with the best found parameters
conf_mat_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(conf_mat_rf, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Random Forest Confusion Matrix with Best Parameters')
plt.show()


