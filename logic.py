import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor

# Set plot style globally to match dark theme
plt.style.use('dark_background')

# ==========================================
# PART 1: PREPROCESSING LOGIC
# ==========================================

def safe_divideass(mark, total):
    mark = 0 if pd.isna(mark) else float(mark)
    return (mark / total)*3.75 if total != 0 else 0

def safe_dividequi(mark, total):
    mark = 0 if pd.isna(mark) else float(mark)
    return (mark / total)*2 if total != 0 else 0

def preprocess_dataset(file_path="marks_dataset.xlsx"):
    try:
        xls = pd.ExcelFile(file_path)
    except FileNotFoundError:
        return pd.DataFrame()

    sheet_names = xls.sheet_names
    all_sheets_scores = []

    for sheet in sheet_names:
        df = pd.read_excel(file_path, sheet_name=sheet)

        # Identify Assignment and Quiz columns
        assignment_cols = [c for c in df.columns if c.startswith('As:')]
        quiz_cols = [c for c in df.columns if c.startswith('Qz:')]

        # Check for Total row
        if 'Total' not in df.iloc[:, 0].values:
            continue
            
        total_row = df[df.iloc[:,0] == 'Total'].iloc[0]

        assignment_totals = [float(total_row[col]) if pd.notna(total_row[col]) else 0 for col in assignment_cols]
        quiz_totals = [float(total_row[col]) if pd.notna(total_row[col]) else 0 for col in quiz_cols]

        student_rows = df.iloc[3:].copy()

        # Assignments
        assignments_all = []
        for idx, row in student_rows.iterrows():
            percentages = [safe_divideass(row[col], assignment_totals[i]) for i, col in enumerate(assignment_cols)]
            top4 = sorted(percentages, reverse=True)[:4]
            assignments_all.append(sum(top4))

        # Quizzes
        quizzes_all = []
        for idx, row in student_rows.iterrows():
            percentages = [safe_dividequi(row[col], quiz_totals[i]) for i, col in enumerate(quiz_cols)]
            top5 = sorted(percentages, reverse=True)[:5]
            quizzes_all.append(sum(top5))

        student_rows['Assignments'] = assignments_all
        student_rows['Quizzes'] = quizzes_all
        student_rows['Mid1'] = student_rows['S-I'].fillna(0).astype(float)
        student_rows['Mid2'] = student_rows['S-II'].fillna(0).astype(float)
        student_rows['Final'] = student_rows['Final'].fillna(0).astype(float)
        student_rows['Total'] = student_rows['Assignments'] + student_rows['Quizzes'] + student_rows['Mid1'] + student_rows['Mid2'] + student_rows['Final']

        all_sheets_scores.append(student_rows[['Assignments','Quizzes','Mid1','Mid2','Final','Total']])

    if not all_sheets_scores:
        return pd.DataFrame()

    combined_final_scores = pd.concat(all_sheets_scores, ignore_index=True)
    combined_final_scores.fillna(0, inplace=True)
    combined_final_scores.to_csv("preprocessed_dataset.csv", index=False)
    
    return combined_final_scores

# ==========================================
# PART 2: EDA LOGIC (Visualization)
# ==========================================

def plot_histogram(df, col):
    fig, ax = plt.subplots(figsize=(10, 6))
    # Using a brown/orange palette for the dark theme
    sns.histplot(df[col], kde=True, bins=15, ax=ax, color='#D35400')
    ax.set_title(f"Histogram of {col}", fontsize=15, color='white')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    # Make background transparent for app integration
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    return fig

def plot_boxplot(df, col):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x=df[col], ax=ax, color='#E67E22')
    ax.set_title(f"Boxplot of {col}", fontsize=15, color='white')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    return fig

def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    # 'copper' colormap fits the brown theme well
    sns.heatmap(df.corr(), annot=True, cmap='copper', ax=ax, fmt=".2f")
    ax.set_title("Correlation Heatmap", fontsize=15, color='white')
    ax.tick_params(colors='white')
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelcolor='white')
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    return fig

# ==========================================
# PART 3: MODELING LOGIC
# ==========================================

def evaluate_models(X, y, poly_degree=None, bootstrap=True, n_boot=500):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}
    models = {}

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    results['Linear'] = {
        'MAE': mean_absolute_error(y_test, y_pred_lr),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_lr)),
        'R2': r2_score(y_test, y_pred_lr),
        'Train_R2': r2_score(y_train, lr.predict(X_train))
    }
    models['Linear'] = {'model': lr, 'type': 'linear'}

    # Polynomial Regression
    if poly_degree:
        poly = PolynomialFeatures(degree=poly_degree)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)
        pr = LinearRegression()
        pr.fit(X_train_poly, y_train)
        y_pred_poly = pr.predict(X_test_poly)
        results[f'Polynomial_{poly_degree}'] = {
            'MAE': mean_absolute_error(y_test, y_pred_poly),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_poly)),
            'R2': r2_score(y_test, y_pred_poly),
            'Train_R2': r2_score(y_train, pr.predict(X_train_poly))
        }
        models[f'Polynomial_{poly_degree}'] = {'model': pr, 'type': 'poly', 'degree': poly_degree}

    # Dummy Regressor
    dummy = DummyRegressor(strategy='mean')
    dummy.fit(X_train, y_train)
    y_dummy = dummy.predict(X_test)
    results['Dummy'] = {
        'MAE': mean_absolute_error(y_test, y_dummy),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_dummy)),
        'R2': r2_score(y_test, y_dummy),
        'Train_R2': r2_score(y_train, dummy.predict(X_train))
    }
    models['Dummy'] = {'model': dummy, 'type': 'dummy'}

    # Bootstrapping
    if bootstrap:
        for name, info in models.items():
            model = info['model']
            if info['type'] == 'poly':
                X_tr = poly.fit_transform(X_train)
            else:
                X_tr = X_train
            y_tr = y_train
            X_te = X_test if info['type']!='poly' else poly.transform(X_test)
            y_te = y_test
            
            mae_boot = []
            for _ in range(n_boot):
                idx = np.random.choice(len(X_tr), len(X_tr), replace=True)
                X_sample = X_tr[idx] if info['type']=='poly' else X_tr.iloc[idx]
                y_sample = y_tr.iloc[idx]
                model.fit(X_sample, y_sample)
                y_pred_boot = model.predict(X_te)
                mae_boot.append(mean_absolute_error(y_te, y_pred_boot))
            
            ci_lower = np.percentile(mae_boot, 2.5)
            ci_upper = np.percentile(mae_boot, 97.5)
            results[name]['MAE_95CI'] = (ci_lower, ci_upper)

    return results, models

def create_comparison_table(results):
    table = pd.DataFrame(results).T
    table['MAE_95CI'] = table['MAE_95CI'].apply(lambda x: f"{x[0]:.3f}-{x[1]:.3f}" if x else "")
    table = table[['MAE','RMSE','R2','Train_R2','MAE_95CI']]
    return table

def predict_marks(model_info, input_df):
    model = model_info['model']
    if model_info['type'] == 'poly':
        poly = PolynomialFeatures(degree=model_info['degree'])
        input_df = poly.fit_transform(input_df)
    return model.predict(input_df)