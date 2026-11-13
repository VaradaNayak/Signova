# SIGNOVA Data Structure

This folder contains the financial and market data used by SIGNOVA for stock-selection modelling and early detection of model failure.

## Planned Data Components

### 1. Historical Stock Market Data
Historical stock prices and trading information will be used to calculate stock returns and market-based indicators.

**Examples:** Open, High, Low, Close, Adjusted Close and Volume.

### 2. Predictor Variables
Financial and market indicators will be used as predictors for the stock-selection model.

**Examples:** momentum, volatility, valuation-related indicators and other available financial factors.

### 3. Target Variable
The target represents the future return of a stock over a defined prediction horizon.

### 4. Monitoring Data
SIGNOVA will compare recent predictor behaviour and model performance with historical patterns to identify changes in predictor–return relationships.

## Data Flow

Raw Financial Data → Data Cleaning → Feature Engineering → Stock Selection Model → Performance Monitoring → Early Failure Detection