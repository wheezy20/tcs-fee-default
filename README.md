# TCS Fee Default Prediction System

A full-stack data analytics project predicting student fee default at
Treasures Christian School (TCS), Ho, Volta Region, Ghana.

Built as part of an MSc in Data Science and Analytics at Academic City University.

## Tech Stack
- **PostgreSQL** — data storage and querying
- **Python** — data processing and modelling
- **Scikit-learn** — logistic regression model (AUC: 0.9417, Accuracy: 89%)
- **Streamlit + Plotly** — interactive multi-page dashboard
- **Docker + Docker Compose** — containerised deployment

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/tcs-fee-default.git
cd tcs-fee-default
```

### 2. Create your .env file
Create a file called `.env` in the root folder with the following content:
```
POSTGRES_USER=tcs_user
POSTGRES_PASSWORD=tcs_pass123
POSTGRES_DB=tcs_db
POSTGRES_HOST=db
POSTGRES_PORT=5432
```

### 3. Add the dataset
The dataset is not included in this repository to protect student privacy.
Place the anonymised file `tcs_fee_dataset_anon.csv` in the `data/` folder.
The dataset can be requested from the author.

### 4. Start everything with one command
```bash
docker compose up --build
```
This will:
- Pull and start a PostgreSQL 15 container
- Automatically create the table and load all 2,280 records
- Build and start the Streamlit dashboard

### 5. Open the dashboard
Visit: **http://localhost:8501**

### 6. Validate the database (optional)
```bash
docker exec tcs_dashboard python src/01_validate_db.py
```

## Project Structure
```
tcs-fee-default/
├── data/                    # Dataset folder (not pushed to GitHub)
├── db/
│   └── init.sql             # PostgreSQL table creation and data loading
├── src/
│   ├── 01_validate_db.py    # Database connection and validation script
│   ├── model.py             # Logistic regression model pipeline
│   └── 03_dashboard.py      # Streamlit interactive dashboard
├── .streamlit/
│   └── config.toml          # Streamlit theme configuration
├── docker-compose.yml       # Defines PostgreSQL + Streamlit services
├── Dockerfile               # Builds the Python app container
├── requirements.txt         # Python dependencies
├── .env                     # Database credentials (not pushed to GitHub)
└── .gitignore               # Excludes data, credentials, and cache files
```

## Dashboard Pages
1. **Overview** — KPI cards, payment status breakdown, default rate trends
2. **Exploratory Analysis** — distributions, boxplots, correlation heatmap
3. **Default Risk Factors** — categorical analysis, year × term heatmap
4. **Prediction Model** — confusion matrix, ROC curve, feature coefficients
5. **Student Risk Lookup** — search any student by ID, view payment history

## Key Findings
- Overall default rate: **23.2%**
- Term 2 consistently records the highest default rate (~27%)
- Post-fee-restructuring students default at ~40% vs ~12% pre-restructuring
- Model accuracy: **89%** | ROC-AUC: **0.9417**
- Strongest protective predictor: compliance with final payment policy (β = -2.91)
- Strongest risk predictor: days to first payment (β = +1.63)

## Data Privacy
All student names and IDs have been anonymised before use in this project.
The original dataset is not included in this repository.

## Author
Eyram — MSc Data Science and Analytics, Academic City University College, Accra, Ghana
