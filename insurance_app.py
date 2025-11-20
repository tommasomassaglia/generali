from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from nicegui import ui, app
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from io import BytesIO
import base64

# Set dark theme for matplotlib
plt.style.use('dark_background')
sns.set_theme(style="darkgrid", palette="viridis")

# Load and prepare data
@ui.page('/insurance')
def insurance_dashboard():
    # Load data
    insurance_data = pd.read_csv('data/Insurance.csv')
    
    # Encode categorical features
    insurance_encoded = insurance_data.copy()
    le_sex = LabelEncoder()
    le_smoker = LabelEncoder()
    le_region = LabelEncoder()
    
    insurance_encoded['sex'] = le_sex.fit_transform(insurance_encoded['sex'])
    insurance_encoded['smoker'] = le_smoker.fit_transform(insurance_encoded['smoker'])
    insurance_encoded['region'] = le_region.fit_transform(insurance_encoded['region'])
    
    # Feature selection and preprocessing
    numerical_features = ['age', 'bmi', 'children', 'charges']
    all_features = numerical_features + ['sex', 'smoker', 'region', 'insuranceclaim']
    
    corr_with_claim = insurance_encoded[all_features].corr()['insuranceclaim'].drop('insuranceclaim')
    features_to_keep = corr_with_claim[abs(corr_with_claim) >= 0.25].index.tolist()
    
    # Train/test split
    selected_features = features_to_keep + ['insuranceclaim']
    insurance_filtered = insurance_encoded[selected_features].copy()
    
    X = insurance_filtered.drop(['insuranceclaim'], axis=1)
    y = insurance_filtered['insuranceclaim']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)
    
    # Outlier removal (training only)
    def detect_outliers_iqr(df, features):
        outlier_indices = set()
        for feature in features:
            if feature in df.columns:
                Q1, Q3 = df[feature].quantile(0.25), df[feature].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound, upper_bound = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                feature_outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)].index
                outlier_indices.update(feature_outliers)
        return list(outlier_indices)
    
    numerical_cols = [f for f in features_to_keep if f in numerical_features]
    train_outlier_indices = detect_outliers_iqr(train_data, numerical_cols)
    
    train_data_clean = train_data.drop(train_outlier_indices).copy()
    test_data_realistic = test_data.copy()
    
    # Feature normalization
    X_train = train_data_clean[features_to_keep]
    X_test = test_data_realistic[features_to_keep]
    y_train = train_data_clean['insuranceclaim']
    y_test = test_data_realistic['insuranceclaim']
    
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = {}
    for name, clf in classifiers.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        results[name] = {
            'model': clf,
            'mae': mae,
            'rmse': rmse,
            'predictions': y_pred
        }
    
    best_model_name = min(results.keys(), key=lambda x: results[x]['mae'])
    best_model = results[best_model_name]['model']
    
    # Helper function to convert plots to base64
    def plot_to_base64(fig):
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', facecolor='#1e1e1e')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return f'data:image/png;base64,{img_base64}'
    
    # UI Layout
    with ui.header().classes('bg-slate-900 text-white'):
        ui.label('🏥 Insurance Claims Prediction Dashboard').classes('text-2xl font-bold')
    
    with ui.tabs().classes('w-full') as tabs:
        # Tab 1: Overview
        with ui.tab('📊 Overview'):
            with ui.card().classes('w-full'):
                ui.label('Dataset Overview').classes('text-xl font-bold')
                ui.label(f'Total Samples: {len(insurance_encoded)}')
                ui.label(f'Training Samples: {len(train_data_clean)}')
                ui.label(f'Test Samples: {len(test_data_realistic)}')
                ui.label(f'Features Used: {", ".join(features_to_keep)}')
                
                # Claim distribution
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                claim_counts = insurance_encoded['insuranceclaim'].value_counts()
                ax1.bar(['No Claim (0)', 'Claim (1)'], claim_counts.values, color=['green', 'red'], alpha=0.7)
                ax1.set_title('Insurance Claim Distribution')
                ax1.set_ylabel('Count')
                
                ax2.pie(claim_counts.values, labels=['No Claim', 'Claim'], autopct='%1.1f%%', 
                       colors=['green', 'red'], startangle=90)
                ax2.set_title('Claim Proportion')
                
                img_url = plot_to_base64(fig)
                ui.html(f'<img src="{img_url}" style="width: 100%; max-width: 800px;"/>', sanitize=False)
        
        # Tab 2: Data Analysis
        with ui.tab('📈 Analysis'):
            with ui.card().classes('w-full'):
                ui.label('Feature Distributions').classes('text-lg font-bold')
                
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                for i, feature in enumerate(numerical_features):
                    ax = axes[i // 2, i % 2]
                    sns.histplot(data=insurance_encoded, x=feature, kde=True, alpha=0.7, ax=ax, color='steelblue')
                    ax.set_title(f'Distribution of {feature.title()}')
                    ax.set_xlabel(feature.title())
                
                img_url = plot_to_base64(fig)
                ui.html(f'<img src="{img_url}" style="width: 100%;"/>', sanitize=False)
            
            with ui.card().classes('w-full'):
                ui.label('Correlation Heatmap').classes('text-lg font-bold')
                
                fig, ax = plt.subplots(figsize=(10, 8))
                corr_matrix = insurance_encoded[all_features].corr()
                sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, 
                           square=True, fmt='.2f', ax=ax, cbar_kws={"shrink": .8})
                ax.set_title('Feature Correlation Heatmap')
                
                img_url = plot_to_base64(fig)
                ui.html(f'<img src="{img_url}" style="width: 100%;"/>', sanitize=False)
        
        # Tab 3: ML Results
        with ui.tab('🤖 ML Results'):
            with ui.card().classes('w-full'):
                ui.label('Model Performance').classes('text-xl font-bold')
                
                summary_data = {
                    'Model': list(results.keys()),
                    'MAE': [results[name]['mae'] for name in results.keys()],
                    'RMSE': [results[name]['rmse'] for name in results.keys()]
                }
                summary_df = pd.DataFrame(summary_data).sort_values('MAE', ascending=True)
                
                ui.label(f'Best Model: {best_model_name}').classes('text-lg font-semibold text-green-400')
                ui.label(f'MAE: {summary_df.iloc[0]["MAE"]:.4f}').classes('text-lg font-semibold text-green-400')
                
                # Display table
                with ui.table() as table:
                    table.props('row-key=index')
                    with table.header():
                        with table.row():
                            ui.table_column('Model')
                            ui.table_column('MAE')
                            ui.table_column('RMSE')
                    
                    for _, row in summary_df.iterrows():
                        with table.row():
                            ui.table_column(row['Model'])
                            ui.table_column(f"{row['MAE']:.4f}")
                            ui.table_column(f"{row['RMSE']:.4f}")
            
            with ui.card().classes('w-full'):
                ui.label('PCA Visualization').classes('text-lg font-bold')
                
                # PCA analysis
                X_pca = insurance_encoded[numerical_features].copy()
                scaler_pca = StandardScaler()
                X_scaled = scaler_pca.fit_transform(X_pca)
                
                pca = PCA(n_components=2)
                X_pca_transformed = pca.fit_transform(X_scaled)
                
                pca_df = pd.DataFrame(data=X_pca_transformed, columns=['PC1', 'PC2'])
                pca_df['insuranceclaim'] = insurance_encoded['insuranceclaim'].values
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                
                sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='insuranceclaim', 
                               palette=['green', 'red'], alpha=0.6, ax=ax1)
                ax1.set_title('PCA: Claim Status Distribution')
                ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
                ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
                
                ax2.bar(['PC1', 'PC2'], pca.explained_variance_ratio_, color=['steelblue', 'lightcoral'])
                ax2.set_title('PCA Explained Variance')
                ax2.set_ylabel('Explained Variance Ratio')
                for i, v in enumerate(pca.explained_variance_ratio_):
                    ax2.text(i, v + 0.01, f'{v:.1%}', ha='center', va='bottom')
                
                img_url = plot_to_base64(fig)
                ui.html(f'<img src="{img_url}" style="width: 100%;"/>', sanitize=False)
        
        # Tab 4: Prediction
        with ui.tab('🔮 Prediction'):
            with ui.card().classes('w-full'):
                ui.label('Predict Insurance Claim').classes('text-xl font-bold')
                ui.label(f'Using: {best_model_name}').classes('text-sm italic text-gray-400')
                
                # Input sliders for numerical features
                age_input = ui.slider(min=18, max=65, value=30, label='Age', step=1).classes('w-64')
                bmi_input = ui.slider(min=15, max=55, value=25, label='BMI', step=0.5).classes('w-64')
                children_input = ui.slider(min=0, max=5, value=0, label='Children', step=1).classes('w-64')
                charges_input = ui.slider(min=1000, max=70000, value=10000, label='Charges ($)', step=1000).classes('w-64')
                
                # Input selectors for categorical features
                smoker_select = ui.select(['No', 'Yes'], value='No', label='Smoker').classes('w-64')
                sex_select = ui.select(le_sex.classes_.tolist(), value=le_sex.classes_[0], label='Sex').classes('w-64')
                region_select = ui.select(le_region.classes_.tolist(), value=le_region.classes_[0], label='Region').classes('w-64')
                
                prediction_result = ui.label('').classes('text-lg font-bold')
                
                def predict():
                    # Prepare input
                    input_data = {
                        'age': age_input.value,
                        'bmi': bmi_input.value,
                        'children': children_input.value,
                        'charges': charges_input.value,
                        'sex': le_sex.transform([sex_select.value])[0],
                        'smoker': le_smoker.transform([smoker_select.value])[0],
                        'region': le_region.transform([region_select.value])[0]
                    }
                    
                    # Filter to selected features
                    input_values = [input_data[f] for f in features_to_keep]
                    input_array = np.array(input_values).reshape(1, -1)
                    
                    # Scale
                    input_scaled = scaler.transform(input_array)
                    
                    # Predict
                    prediction = best_model.predict(input_scaled)[0]
                    prediction_proba = best_model.predict_proba(input_scaled)[0] if hasattr(best_model, 'predict_proba') else None
                    
                    if prediction == 1:
                        result_text = '✅ CLAIM LIKELY'
                        result_color = 'text-red-500'
                    else:
                        result_text = '❌ NO CLAIM'
                        result_color = 'text-green-500'
                    
                    prediction_result.text = result_text
                    prediction_result.classes(result_color)
                
                ui.button('Predict', on_click=predict).classes('bg-blue-600 hover:bg-blue-700')

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8080, title='Insurance Claims Dashboard')
