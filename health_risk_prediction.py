
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load the dataset
try:
    data = pd.read_csv('processed_health_data.csv')
except FileNotFoundError:
    print("Error: 'processed_health_data.csv' not found. Make sure the file is in the same directory as the script.")
    exit()

# Drop irrelevant columns
data = data.drop(['Name', 'Address', 'Email'], axis=1)

# Convert categorical columns to numerical using Label Encoding
categorical_cols = data.select_dtypes(include=['object']).columns
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# Separate features and target
X = data.drop('Health_Risk', axis=1)
y = data['Health_Risk']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy}")
