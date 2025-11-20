import pandas as pd
import numpy as np

# NO students
n = 500

 # data
np.random.seed(42)
df = pd.DataFrame({
    'student_id': range(1, n+1),
    'age': np.random.randint(18, 30, size=n),
    'gender': np.random.choice(['Male', 'Female'], size=n),
    'region': np.random.choice(['North', 'South', 'East', 'West'], size=n),
    'high_school_gpa': np.round(np.random.uniform(2.0, 4.0, size=n), 2),
    'test_score': np.random.randint(50, 100, size=n),
    'attendance_rate': np.round(np.random.uniform(0.6, 1.0, size=n), 2),
    'extracurriculars': np.random.randint(0, 5, size=n),
    'previous_failures': np.random.randint(0, 3, size=n),
    'program': np.random.choice(['Engineering', 'Business', 'Arts', 'Science'], size=n),
})


df['enrollment'] = ((df['high_school_gpa'] > 2.5) &
                    (df['test_score'] > 60) &
                    (df['attendance_rate'] > 0.7)).astype(int)

# Save to CSV
df.to_csv('student_data.csv', index=False)
print("student_data.csv created with 500 synthetic students!")
import pandas as pd

#loading the data set
df = pd.read_csv('student_data.csv')
df.head()
#checking for any missing data
df.info()
df.isnull().sum()
df = pd.get_dummies(df, columns=['gender', 'region', 'program'], drop_first=True)
X = df.drop(['student_id', 'enrollment'], axis=1)  # Features
y = df['enrollment']                               # Target
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.ensemble import RandomForestClassifier

# Creating and training model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))


print("\nClassification Report:\n", classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Identify which features influence enrollment most
feat_importances = pd.Series(model.feature_importances_, index=X.columns)
feat_importances.nlargest(10).plot(kind='barh', color='teal')
plt.title("Top 10 Features Influencing Enrollment")
plt.show()
X_test['enrollment_prob'] = model.predict_proba(X_test)[:,1]
at_risk = X_test[X_test['enrollment_prob'] < 0.5]
at_risk.to_csv('at_risk_students.csv', index=False)