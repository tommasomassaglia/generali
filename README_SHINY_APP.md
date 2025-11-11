# 🍷 Wine Quality Analysis - Shiny App

A comprehensive interactive dashboard for exploring wine quality data using Python Shiny with a sleek dark theme.

## 🚀 Features

- **Dataset Overview**: Comprehensive statistics and quality distributions
- **Feature Analysis**: Interactive exploration of wine characteristics  
- **Correlation Analysis**: Heatmaps and feature relationships
- **Advanced Analytics**: PCA visualization and wine type comparisons
- **Machine Learning**: Model comparison and real-time quality prediction
- **Dark Theme**: Professional dark UI optimized for data visualization

## 📋 Prerequisites

This project uses `uv` as the environment manager. Make sure you have it installed:

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 🛠️ Installation & Setup

### 1. Navigate to Project Directory
```bash
cd /path/to/your/generali/project
```

### 2. Install Dependencies
All required packages are already defined in `pyproject.toml`. Install them using:

```bash
uv sync
```

This will install:
- `shiny>=1.5.0` - Web application framework
- `matplotlib>=3.10.7` - Plotting library  
- `pandas>=2.3.3` - Data manipulation
- `numpy>=2.2.6` - Numerical computing
- `scikit-learn>=1.7.2` - Machine learning
- `seaborn>=0.13.2` - Statistical visualization
- `jupyter>=1.1.1` - For notebook support

### 3. Verify Data Files
Ensure the following data files exist in the `data/` directory:
```
data/
├── winequality-red.csv
└── winequality-white.csv
```

## 🚀 Running the Application

### Method 1: Using uv run (Recommended)
```bash
uv run shiny run winequality_app.py
```

### Method 2: Activate Environment and Run
```bash
# Activate the virtual environment
source .venv/bin/activate  # On Linux/Mac
# or
.venv\Scripts\activate     # On Windows

# Run the app
shiny run winequality_app.py
```

### Method 3: Development Mode with Auto-reload
```bash
uv run shiny run winequality_app.py --reload
```

## 🌐 Accessing the Application

Once the application starts, you'll see output similar to:
```
INFO:     Started server process [1234]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Open your web browser and navigate to: **http://127.0.0.1:8000**

## 📊 Application Sections

### 1. 📊 Dataset Overview
- **Dataset Statistics**: Total samples, wine type distribution
- **Quality Distribution**: Histograms and bar charts
- **Feature Distributions**: Interactive exploration of individual features

### 2. 🔗 Correlations  
- **Correlation Heatmap**: Visual correlation matrix of all features
- **Quality Relationships**: Scatter plots showing how features relate to wine quality

### 3. 📈 Advanced Analysis
- **PCA Visualization**: Principal component analysis showing data clustering
- **Wine Type Comparisons**: Box plots comparing red vs white wines

### 4. 🤖 Machine Learning
- **Model Performance**: Comparison of 5 different ML algorithms
- **Quality Prediction**: Interactive tool to predict wine quality based on:
  - Alcohol percentage (8-15%)
  - Density (0.99-1.01)
  - Volatile acidity (0-2)

## 🎨 Design Features

- **Dark Theme**: Professional dark UI optimized for extended viewing
- **Responsive Layout**: Cards and panels that adapt to screen size  
- **Interactive Controls**: Dropdowns, sliders, and buttons for data exploration
- **Real-time Updates**: Dynamic plots that update based on user selections
- **Modern Typography**: Clean, readable fonts and spacing

## 🔧 Troubleshooting

### Port Already in Use
If port 8000 is busy, specify a different port:
```bash
uv run shiny run winequality_app.py --port 8080
```

### Missing Dependencies
If you get import errors, ensure all packages are installed:
```bash
uv sync --force-sync
```

### Data File Issues
If you get data loading errors, verify:
1. Files exist in `data/` directory
2. Files have correct semicolon (`;`) separators
3. Column names match expected format

### Performance Issues
For better performance with large datasets:
- The app automatically samples data for PCA visualization (1000 samples)
- Close other browser tabs to free memory
- Use a modern web browser (Chrome, Firefox, Safari, Edge)

## 📈 Model Information

The machine learning section trains 5 models:
- **Random Forest**: Ensemble method, typically best performer
- **Gradient Boosting**: Sequential ensemble method  
- **SVM**: Support vector machine
- **Logistic Regression**: Linear method for baseline
- **KNN**: K-nearest neighbors

Models are evaluated using:
- **MAE (Mean Absolute Error)**: Average prediction error
- **RMSE (Root Mean Square Error)**: Penalizes large errors more

## 🔄 Development

To modify the application:

1. **Edit `winequality_app.py`**: Main application file
2. **Use reload mode**: `uv run shiny run winequality_app.py --reload`
3. **Check browser console**: For any JavaScript errors
4. **Monitor terminal**: For Python errors and debugging info

## 📝 Original Analysis

This Shiny app replicates the analysis from `winequality.py` with these enhancements:
- ✅ Interactive visualizations instead of static plots
- ✅ Real-time model predictions
- ✅ Dark theme for better user experience  
- ✅ Responsive web interface
- ✅ Modular navigation between analysis sections

## 🛑 Stopping the Application

Press `Ctrl+C` in the terminal where the app is running to stop the server.

---

**Enjoy exploring wine quality data with this interactive dashboard! 🍷✨**