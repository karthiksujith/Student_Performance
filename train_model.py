import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, make_scorer, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import os

df=pd.read_csv('data/student.csv',sep=';')

print(df.head())

print('\nshape:\n',df.shape)

print('\ncolumns:\n',df.columns)

df.info()

print('\nnull values:\n',df.isnull().sum())

print('\nduplicated rows:\n',df.duplicated().sum())

print('\nG3 value counts:\n',df['G3'].value_counts().sort_index())

print('\nstatistics:\n',df.describe())


plt.figure(figsize=(10,5))
plt.hist(df['G3'],bins=20,edgecolor='black')
plt.title('Distribution of Final Grade')
plt.xlabel('Final Grade ')
plt.ylabel('Number of Students')
plt.tight_layout()
plt.show()


df['performance'] = df['G3'].apply(
    lambda grade: 'Pass' if grade >= 10 else 'At Risk'
)

print('\nperformance distribution:\n',df['performance'].value_counts())

FEATURES=[
    'studytime',
    'failures',
    'absences',
    'schoolsup',
    'famsup',
    'paid',
    'higher',
    'Medu',
    'Fedu',
    'traveltime'
]

X=df[FEATURES]
y=df['performance']

print('\nFeatures(X):\n',X.columns.to_list())
print('\nno of features:\n',X.shape[1])
print('\nTarget(y):\n',y.head())


numerical_features = X.select_dtypes(
    include=['int64','float64']
).columns

categorical_features = X.select_dtypes(
    include=['object','category','str']
).columns

print('\nNumerical features:\n',list(numerical_features))

print('\nCategorical features:\n',list(categorical_features))


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

print('\nTraining data shape:\n',X_train.shape)
print('\nTest data shape:\n',X_test.shape)
print('\nTraining target:\n',y_train.value_counts())
print('\nTest target:\n',y_test.value_counts())


preprocessor=ColumnTransformer(
    transformers=[
        ('numerical',StandardScaler(),numerical_features),
        ('categorical',OneHotEncoder(handle_unknown='ignore'),categorical_features)
    ]
)
print('\npreprocessor created successfully')

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        class_weight='balanced'
    ),

    'Decision Tree': DecisionTreeClassifier(
        random_state=42,
        class_weight='balanced'
    ),

    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight='balanced'
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    'accuracy': 'accuracy',
    'recall': make_scorer(
        recall_score,
        pos_label='At Risk'
    ),
    'f1': make_scorer(
        f1_score,
        pos_label='At Risk'
    )
}

results = []
trained_models = {}

for name, classifier in models.items():

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('model', classifier)
    ])

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    avg_accuracy = scores['test_accuracy'].mean()
    avg_recall = scores['test_recall'].mean()
    avg_f1 = scores['test_f1'].mean()

    results.append({
        'Model': name,
        'Accuracy': avg_accuracy,
        'Recall': avg_recall,
        'F1 Score': avg_f1
    })

    trained_models[name] = model

    print(f'\n{name}')
    print('Average Accuracy:', avg_accuracy)
    print('Average Recall:', avg_recall)
    print('Average F1 Score:', avg_f1)


comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by='F1 Score',
    ascending=False
)

print('\nCROSS-VALIDATION MODEL COMPARISON:\n')
print(comparison.to_string(index=False))


best_model_name = comparison.iloc[0]['Model']

best_model = trained_models[best_model_name]

print('\nBest Model:', best_model_name)

best_model.fit(X_train, y_train)

pred = best_model.predict(X_test)

acc = accuracy_score(y_test, pred)

recall = recall_score(
    y_test,
    pred,
    pos_label='At Risk'
)

f1 = f1_score(
    y_test,
    pred,
    pos_label='At Risk'
)

print('\nFINAL TEST RESULTS')

print('Accuracy:', acc)
print('Recall:', recall)
print('F1 Score:', f1)

print('\nClassification Report:\n')
print(classification_report(y_test, pred))

cm = confusion_matrix(
    y_test,
    pred,
    labels=['At Risk', 'Pass']
)

print('\nConfusion Matrix:\n', cm)

os.makedirs('models', exist_ok=True)

joblib.dump(
    best_model,
    'models/student_performance_model.pkl'
)

print('\nBest model saved successfully!')