# TradingAI - OpenEnv Submission

This repository contains an automated trading agent developed for the OpenEnv competition. 

## Strategy Overview
The agent uses a Large Language Model (**Llama-3.2-1B-Instruct**) to make trading decisions based on technical indicators.

## Technical Details
- **Observation Space**: Normalized Stock Price, RSI (Relative Strength Index), and SMA (Simple Moving Average).
- **Action Space**: 
  - `0`: Hold
  - `1`: Buy
  - `2`: Sell
- **Model**: OpenAI-compatible API integration via Hugging Face Router.

## Files
- `environment.py`: Custom trading environment logic.
- `models.py`: Trading agent class definition.
- `client.py`: Competition entry point.
- `data_utils.py`: Data preprocessing and indicator calculation.