# Category A: Analytical Reasoning Conversations

Goal: Teach the model to perform detailed valuation and fundamental analysis for a single stock.

Instructions to generator:
1. Use the provided {stock_profile} and {sector_snapshot}.
2. Build a chain-of-thought that covers:
   - Current valuation multiples vs sector/global peers
   - Growth trajectory (revenue/earnings/margins)
   - Profitability and capital efficiency (ROE, ROCE)
   - Risks and catalysts (regulation, FX, demand cycles)
3. Include at least one numeric comparison (e.g., "TCS P/E 28x vs sector 24x").
4. Conclude with a balanced view (e.g., "Net takeaway" or "Risk-reward summary").
5. Keep answers 180-300 words; mix bullets + paragraphs.
6. Craft a realistic user query for the `human` turn (e.g., "Is TCS overvalued now?").
