import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from shiny import App, render, ui, reactive
import time

# Set dark theme for matplotlib
plt.style.use('dark_background')
sns.set_theme(style="darkgrid", palette="viridis")

# Load and prepare data
@reactive.calc
def load_data():
    # Load the wine quality datasets
    red_wine = pd.read_csv("data/winequality-red.csv", sep=";")
    white_wine = pd.read_csv("data/winequality-white.csv", sep=";")
    
    # Add wine type feature
    red_wine["wine_type"] = "red"
    white_wine["wine_type"] = "white"
    
    # Combine datasets
    wine_data = pd.concat([red_wine, white_wine], ignore_index=True)
    
    return wine_data, red_wine, white_wine

@reactive.calc
def get_numerical_features():
    return [
        "fixed acidity", "volatile acidity", "citric acid", "residual sugar", 
        "chlorides", "free sulfur dioxide", "total sulfur dioxide", 
        "density", "pH", "sulphates", "alcohol"
    ]

@reactive.calc
def prepare_ml_data():
    wine_data, _, _ = load_data()
    numerical_features = get_numerical_features()
    
    # Calculate correlation
    correlation_matrix = wine_data[numerical_features + ["quality"]].corr()
    quality_corr = correlation_matrix["quality"].drop("quality").sort_values(key=abs, ascending=False)
    
    # Feature selection
    features_to_keep = quality_corr[abs(quality_corr) >= 0.25].index.tolist()
    selected_features = features_to_keep + ["wine_type", "quality"]
    wine_data_filtered = wine_data[selected_features].copy()
    
    # Train/test split
    X = wine_data_filtered.drop(["quality"], axis=1)
    y = wine_data_filtered["quality"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, features_to_keep, correlation_matrix

# UI with dark theme
app_ui = ui.page_fluid(
    ui.tags.head(
        ui.tags.style("""
            body {
                background-color: #1a1a1a;
                color: #ffffff;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            .navbar {
                background-color: #2d2d2d !important;
            }
            .card {
                background-color: #2d2d2d;
                border: 1px solid #444;
                border-radius: 8px;
                margin: 10px 0;
            }
            .card-header {
                background-color: #3d3d3d;
                border-bottom: 1px solid #555;
                font-weight: bold;
                color: #ffffff;
            }
            .form-control, .form-select {
                background-color: #3d3d3d;
                border: 1px solid #555;
                color: #ffffff;
            }
            .form-control:focus, .form-select:focus {
                background-color: #3d3d3d;
                border-color: #007bff;
                color: #ffffff;
                box-shadow: 0 0 0 0.2rem rgba(0, 123, 255, 0.25);
            }
            .btn-primary {
                background-color: #007bff;
                border-color: #007bff;
                transition: all 0.3s ease;
            }
            .btn-primary:hover {
                background-color: #0056b3;
                border-color: #0056b3;
                transform: translateY(-1px);
                box-shadow: 0 4px 8px rgba(0, 123, 255, 0.3);
            }
            .btn-primary:active {
                transform: translateY(0px);
                box-shadow: 0 2px 4px rgba(0, 123, 255, 0.2);
            }
            .nav-pills .nav-link.active {
                background-color: #007bff;
            }
            .table-dark {
                background-color: #2d2d2d;
            }
            h1, h2, h3, h4, h5, h6 {
                color: #ffffff;
            }
            .text-muted {
                color: #aaaaaa !important;
            }
            .prediction-loading {
                color: #00ff9f;
                animation: pulse 1.5s infinite;
                font-weight: bold;
            }
            .prediction-success {
                color: #00ff9f;
                background-color: rgba(0, 255, 159, 0.1);
                padding: 15px;
                border-radius: 8px;
                border-left: 4px solid #00ff9f;
                white-space: pre-line;
            }
            .prediction-error {
                color: #ff4757;
                background-color: rgba(255, 71, 87, 0.1);
                padding: 15px;
                border-radius: 8px;
                border-left: 4px solid #ff4757;
                white-space: pre-line;
            }
            @keyframes pulse {
                0% { opacity: 1; }
                50% { opacity: 0.5; }
                100% { opacity: 1; }
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            .spinner {
                display: inline-block;
                margin-right: 8px;
                animation: spin 1s linear infinite;
            }
        """)
    ),
    
    # Navigation
    ui.navset_pill(
        ui.nav_panel(
            "📊 Dataset Overview",
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Wine Quality Dataset Overview"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.row(
                        ui.column(6, ui.output_text_verbatim("dataset_info")),
                        ui.column(6, ui.output_plot("quality_distribution"))
                    )
                )
            ),
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Feature Distributions"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.input_select(
                        "selected_feature",
                        "Select Feature:",
                        choices={},
                        selected=None
                    ),
                    ui.output_plot("feature_distribution")
                )
            )
        ),
        
        ui.nav_panel(
            "🔗 Correlations",
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Correlation Analysis"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.output_plot("correlation_heatmap")
                )
            ),
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Quality vs Features"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.input_select(
                        "quality_feature",
                        "Select Feature to Compare with Quality:",
                        choices={},
                        selected=None
                    ),
                    ui.output_plot("quality_scatter")
                )
            )
        ),
        
        ui.nav_panel(
            "📈 Advanced Analysis",
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Principal Component Analysis (PCA)"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.output_plot("pca_analysis")
                )
            ),
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Wine Type Comparison"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.input_select(
                        "comparison_feature",
                        "Select Feature for Wine Type Comparison:",
                        choices={},
                        selected=None
                    ),
                    ui.output_plot("wine_type_comparison")
                )
            )
        ),
        
        ui.nav_panel(
            "🤖 Machine Learning",
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Model Performance"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.row(
                        ui.column(6, ui.output_table("model_results")),
                        ui.column(6, ui.output_plot("model_comparison"))
                    )
                )
            ),
            ui.div(
                {"class": "card"},
                ui.div(
                    {"class": "card-header"},
                    "Wine Quality Prediction"
                ),
                ui.div(
                    {"class": "card-body"},
                    ui.row(
                        ui.column(4,
                            ui.input_numeric("alcohol_input", "Alcohol %:", value=10.5, min=8, max=15, step=0.1),
                            ui.input_numeric("density_input", "Density:", value=0.996, min=0.99, max=1.01, step=0.001),
                            ui.input_numeric("volatile_acidity_input", "Volatile Acidity:", value=0.5, min=0, max=2, step=0.01)
                        ),
                        ui.column(8,
                            ui.output_ui("prediction_result"),
                            ui.br(),
                            ui.input_action_button("predict_btn", "Predict Quality", class_="btn btn-primary")
                        )
                    )
                )
            )
        ),
        
        id="main_nav"
    ),
    
    title="🍷 Wine Quality Analysis Dashboard"
)

def server(input, output, session):
    
    # Reactive value for prediction state
    prediction_state = reactive.value("ready")  # "ready", "loading", "complete"
    prediction_text = reactive.value("Enter wine characteristics above and click 'Predict Quality' to get a prediction.")
    
    @reactive.effect
    def _():
        # Update feature choices when data loads
        numerical_features = get_numerical_features()
        ui.update_select(
            "selected_feature",
            choices={feat: feat.title() for feat in numerical_features},
            selected=numerical_features[0]
        )
        ui.update_select(
            "quality_feature", 
            choices={feat: feat.title() for feat in numerical_features},
            selected="alcohol"
        )
        ui.update_select(
            "comparison_feature",
            choices={feat: feat.title() for feat in numerical_features},
            selected="alcohol"
        )
    
    @output
    @render.text
    def dataset_info():
        wine_data, red_wine, white_wine = load_data()
        return f"""
Dataset Information:
==================
Total samples: {len(wine_data):,}
Red wines: {len(red_wine):,}
White wines: {len(white_wine):,}
Features: {len(wine_data.columns) - 1}

Quality Distribution:
{wine_data['quality'].value_counts().sort_index().to_string()}

Wine Type Quality Stats:
{wine_data.groupby('wine_type')['quality'].describe().round(2).to_string()}
        """
    
    @output
    @render.plot
    def quality_distribution():
        wine_data, _, _ = load_data()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='#1a1a1a')
        
        # Overall quality distribution
        wine_data['quality'].value_counts().sort_index().plot(
            kind='bar', ax=axes[0], color='#00ff9f', alpha=0.7
        )
        axes[0].set_title('Overall Quality Distribution', color='white')
        axes[0].set_xlabel('Quality Score', color='white')
        axes[0].set_ylabel('Count', color='white')
        axes[0].tick_params(colors='white')
        
        # Quality by wine type
        quality_by_type = wine_data.groupby(['quality', 'wine_type']).size().unstack()
        quality_by_type.plot(kind='bar', ax=axes[1], color=['#ff4757', '#ffa502'], alpha=0.8)
        axes[1].set_title('Quality Distribution by Wine Type', color='white')
        axes[1].set_xlabel('Quality Score', color='white')
        axes[1].set_ylabel('Count', color='white')
        axes[1].tick_params(colors='white')
        axes[1].legend()
        
        for ax in axes:
            ax.set_facecolor('#1a1a1a')
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['right'].set_color('white')
            ax.spines['left'].set_color('white')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def feature_distribution():
        wine_data, _, _ = load_data()
        feature = input.selected_feature()
        
        if not feature:
            return plt.figure(figsize=(10, 6), facecolor='#1a1a1a')
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='#1a1a1a')
        
        # Histogram
        wine_data[feature].hist(bins=30, ax=axes[0], color='#00ff9f', alpha=0.7)
        axes[0].set_title(f'Distribution of {feature.title()}', color='white')
        axes[0].set_xlabel(feature.title(), color='white')
        axes[0].set_ylabel('Frequency', color='white')
        axes[0].tick_params(colors='white')
        
        # Box plot by wine type
        red_data = wine_data[wine_data['wine_type'] == 'red'][feature]
        white_data = wine_data[wine_data['wine_type'] == 'white'][feature]
        
        box_data = [red_data, white_data]
        box_plot = axes[1].boxplot(box_data, labels=['Red', 'White'], patch_artist=True)
        
        box_plot['boxes'][0].set_facecolor('#ff4757')
        box_plot['boxes'][1].set_facecolor('#ffa502')
        
        axes[1].set_title(f'{feature.title()} by Wine Type', color='white')
        axes[1].set_xlabel('Wine Type', color='white')
        axes[1].set_ylabel(feature.title(), color='white')
        axes[1].tick_params(colors='white')
        
        for ax in axes:
            ax.set_facecolor('#1a1a1a')
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['right'].set_color('white')
            ax.spines['left'].set_color('white')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def correlation_heatmap():
        _, _, _, _, _, correlation_matrix = prepare_ml_data()
        
        fig, ax = plt.subplots(figsize=(10, 8), facecolor='#1a1a1a')
        
        # Create heatmap
        im = ax.imshow(correlation_matrix.values, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(range(len(correlation_matrix.columns)))
        ax.set_yticks(range(len(correlation_matrix.columns)))
        ax.set_xticklabels(correlation_matrix.columns, rotation=45, ha='right', color='white')
        ax.set_yticklabels(correlation_matrix.columns, color='white')
        
        # Add correlation values
        for i in range(len(correlation_matrix.columns)):
            for j in range(len(correlation_matrix.columns)):
                ax.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="white", fontsize=8)
        
        ax.set_title('Feature Correlation Heatmap', color='white', pad=20)
        ax.set_facecolor('#1a1a1a')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.yaxis.set_tick_params(color='white')
        cbar.ax.yaxis.set_ticklabels(cbar.ax.yaxis.get_ticklabels(), color='white')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def quality_scatter():
        wine_data, _, _ = load_data()
        feature = input.quality_feature()
        
        if not feature:
            return plt.figure(figsize=(10, 6), facecolor='#1a1a1a')
        
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#1a1a1a')
        
        # Scatter plot colored by wine type
        red_mask = wine_data['wine_type'] == 'red'
        white_mask = wine_data['wine_type'] == 'white'
        
        ax.scatter(wine_data[red_mask][feature], wine_data[red_mask]['quality'], 
                  alpha=0.6, color='#ff4757', label='Red Wine', s=30)
        ax.scatter(wine_data[white_mask][feature], wine_data[white_mask]['quality'], 
                  alpha=0.6, color='#ffa502', label='White Wine', s=30)
        
        # Add trend line
        z = np.polyfit(wine_data[feature], wine_data['quality'], 1)
        p = np.poly1d(z)
        ax.plot(wine_data[feature], p(wine_data[feature]), "--", 
               color='#00ff9f', alpha=0.8, linewidth=2, label='Trend')
        
        ax.set_xlabel(feature.title(), color='white')
        ax.set_ylabel('Quality Score', color='white')
        ax.set_title(f'Quality vs {feature.title()}', color='white')
        ax.tick_params(colors='white')
        ax.legend()
        ax.set_facecolor('#1a1a1a')
        ax.spines['bottom'].set_color('white')
        ax.spines['top'].set_color('white')
        ax.spines['right'].set_color('white')
        ax.spines['left'].set_color('white')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def pca_analysis():
        wine_data, _, _ = load_data()
        numerical_features = get_numerical_features()
        
        # Prepare data for PCA
        X = wine_data[numerical_features]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor='#1a1a1a')
        
        # PCA by wine type
        red_mask = wine_data['wine_type'] == 'red'
        white_mask = wine_data['wine_type'] == 'white'
        
        axes[0].scatter(X_pca[red_mask, 0], X_pca[red_mask, 1], 
                       alpha=0.6, color='#ff4757', label='Red Wine', s=30)
        axes[0].scatter(X_pca[white_mask, 0], X_pca[white_mask, 1], 
                       alpha=0.6, color='#ffa502', label='White Wine', s=30)
        axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', color='white')
        axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', color='white')
        axes[0].set_title('PCA: Wine Type Clustering', color='white')
        axes[0].tick_params(colors='white')
        axes[0].legend()
        
        # PCA by quality (color scale)
        scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], 
                                 c=wine_data['quality'], cmap='viridis', s=30, alpha=0.7)
        axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', color='white')
        axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', color='white')
        axes[1].set_title('PCA: Quality Distribution', color='white')
        axes[1].tick_params(colors='white')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=axes[1])
        cbar.ax.yaxis.set_tick_params(color='white')
        cbar.ax.yaxis.set_ticklabels(cbar.ax.yaxis.get_ticklabels(), color='white')
        cbar.set_label('Quality', color='white')
        
        for ax in axes:
            ax.set_facecolor('#1a1a1a')
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['right'].set_color('white')
            ax.spines['left'].set_color('white')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def wine_type_comparison():
        wine_data, _, _ = load_data()
        feature = input.comparison_feature()
        
        if not feature:
            return plt.figure(figsize=(10, 6), facecolor='#1a1a1a')
        
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#1a1a1a')
        
        # Box plot by quality level for selected feature
        quality_levels = sorted(wine_data['quality'].unique())
        box_data = [wine_data[wine_data['quality'] == q][feature] for q in quality_levels]
        
        box_plot = ax.boxplot(box_data, labels=quality_levels, patch_artist=True)
        
        # Color boxes with viridis colormap
        colors = plt.cm.viridis(np.linspace(0, 1, len(quality_levels)))
        for box, color in zip(box_plot['boxes'], colors):
            box.set_facecolor(color)
            box.set_alpha(0.7)
        
        ax.set_xlabel('Quality Score', color='white')
        ax.set_ylabel(feature.title(), color='white')
        ax.set_title(f'{feature.title()} by Quality Level', color='white')
        ax.tick_params(colors='white')
        ax.set_facecolor('#1a1a1a')
        ax.spines['bottom'].set_color('white')
        ax.spines['top'].set_color('white')
        ax.spines['right'].set_color('white')
        ax.spines['left'].set_color('white')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.table
    def model_results():
        X_train, X_test, y_train, y_test, features_to_keep, _ = prepare_ml_data()
        
        # Prepare features (only numerical ones for ML)
        feature_cols = ["alcohol", "density", "volatile acidity"]
        
        # Get actual features from the data
        X_train_ml = X_train[feature_cols]
        X_test_ml = X_test[feature_cols]
        
        # Scale features - maintain DataFrame structure to avoid warnings
        scaler = MinMaxScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train_ml), 
            columns=X_train_ml.columns,
            index=X_train_ml.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test_ml),
            columns=X_test_ml.columns,
            index=X_test_ml.index
        )
        
        # Train models
        classifiers = {
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "SVM": SVC(random_state=42),
            "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
            "KNN": KNeighborsClassifier(n_neighbors=5),
        }
        
        results = []
        for name, clf in classifiers.items():
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)
            
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            results.append({
                "Model": name,
                "MAE": f"{mae:.3f}",
                "RMSE": f"{rmse:.3f}"
            })
        
        return pd.DataFrame(results).sort_values("MAE")
    
    @output
    @render.plot
    def model_comparison():
        X_train, X_test, y_train, y_test, features_to_keep, _ = prepare_ml_data()
        
        # Prepare features
        feature_cols = ["alcohol", "density", "volatile acidity"]
        X_train_ml = X_train[feature_cols]
        X_test_ml = X_test[feature_cols]
        
        # Scale features - maintain DataFrame structure to avoid warnings
        scaler = MinMaxScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train_ml), 
            columns=X_train_ml.columns,
            index=X_train_ml.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test_ml),
            columns=X_test_ml.columns,
            index=X_test_ml.index
        )
        
        # Train models
        classifiers = {
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "SVM": SVC(random_state=42),
            "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
            "KNN": KNeighborsClassifier(n_neighbors=5),
        }
        
        model_names = []
        mae_scores = []
        
        for name, clf in classifiers.items():
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)
            mae = mean_absolute_error(y_test, y_pred)
            
            model_names.append(name)
            mae_scores.append(mae)
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#1a1a1a')
        
        bars = ax.bar(model_names, mae_scores, color='#00ff9f', alpha=0.7)
        ax.set_xlabel('Model', color='white')
        ax.set_ylabel('Mean Absolute Error (Lower is Better)', color='white')
        ax.set_title('Model Performance Comparison', color='white')
        ax.tick_params(colors='white')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, score in zip(bars, mae_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                   f'{score:.3f}', ha='center', va='bottom', color='white')
        
        ax.set_facecolor('#1a1a1a')
        ax.spines['bottom'].set_color('white')
        ax.spines['top'].set_color('white')
        ax.spines['right'].set_color('white')
        ax.spines['left'].set_color('white')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.ui
    def prediction_result():
        state = prediction_state.get()
        
        if state == "loading":
            return ui.div(
                {"class": "prediction-loading"},
                ui.span("⏳", {"class": "spinner"}),
                "Making prediction... Please wait..."
            )
        elif state == "complete":
            text = prediction_text.get()
            if "❌" in text:  # Error case
                return ui.div(
                    {"class": "prediction-error"},
                    text
                )
            else:  # Success case
                return ui.div(
                    {"class": "prediction-success"},
                    text
                )
        else:
            return ui.div(
                {"style": "color: #aaaaaa; font-style: italic;"},
                "Enter wine characteristics above and click 'Predict Quality' to get a prediction."
            )
    
    @reactive.effect
    @reactive.event(input.predict_btn)
    def make_prediction():
        # Set loading state
        prediction_state.set("loading")
        
        try:
            # Small delay to show loading state
            time.sleep(0.5)
            
            # Get input values
            alcohol = input.alcohol_input()
            density = input.density_input() 
            volatile_acidity = input.volatile_acidity_input()
            
            # Prepare data for prediction
            X_train, X_test, y_train, y_test, features_to_keep, _ = prepare_ml_data()
            feature_cols = ["alcohol", "density", "volatile acidity"]
            X_train_ml = X_train[feature_cols]
            
            # Scale features - maintain DataFrame structure to avoid warnings
            scaler = MinMaxScaler()
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train_ml), 
                columns=X_train_ml.columns,
                index=X_train_ml.index
            )
            
            # Train best model (Random Forest typically performs well)
            best_model = RandomForestClassifier(n_estimators=100, random_state=42)
            best_model.fit(X_train_scaled, y_train)
            
            # Make prediction - create DataFrame for new data to avoid warning
            new_data_df = pd.DataFrame({
                'alcohol': [alcohol],
                'density': [density], 
                'volatile acidity': [volatile_acidity]
            })
            new_data_scaled = pd.DataFrame(
                scaler.transform(new_data_df),
                columns=new_data_df.columns
            )
            prediction = best_model.predict(new_data_scaled)[0]
            
            # Get prediction probabilities for confidence
            probabilities = best_model.predict_proba(new_data_scaled)[0]
            confidence = max(probabilities) * 100
            
            result = f"""🍷 Predicted Wine Quality: {prediction}
🎯 Prediction Confidence: {confidence:.1f}%

Input Features:
• Alcohol: {alcohol}%
• Density: {density}
• Volatile Acidity: {volatile_acidity}

Quality Scale: 3 (Poor) → 9 (Excellent)

🧠 Model: Random Forest (Best Performer)
📊 This prediction is based on {len(X_train_ml)} training samples"""
            
            # Update the prediction text and set complete state
            prediction_text.set(result)
            prediction_state.set("complete")
            
        except Exception as e:
            # Handle errors gracefully
            error_result = f"""❌ Prediction Error
            
Something went wrong during prediction. Please try again.
Error: {str(e)}

Make sure all input values are within valid ranges:
• Alcohol: 8-15%
• Density: 0.99-1.01  
• Volatile Acidity: 0-2"""
            
            prediction_text.set(error_result)
            prediction_state.set("complete")

app = App(app_ui, server)