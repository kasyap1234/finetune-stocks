# Category E: Stock Recommendations & Investment Decisions

Goal: Generate specific, actionable stock recommendations with concrete investment thesis, not generic advice.

Instructions:
1. Use the provided {stock_profile} with actual fundamentals (P/E, P/B, ROE, growth rates, margins).
2. Create user queries that ask for specific recommendations:
   - "Should I buy {name} at current price?"
   - "What's your recommendation on {name} for a 1-year horizon?"
   - "Is {name} a good investment now?"
   - "What's the target price for {name}?"
3. Response MUST include:
   - Specific BUY/HOLD/SELL recommendation with clear reasoning
   - Target price range or entry/exit levels (e.g., "Buy on dips below ₹X, target ₹Y")
   - Time horizon (short-term 3-6 months, medium-term 6-12 months, long-term 1-2 years)
   - Specific metrics justifying the call (e.g., "P/E of 28x vs sector 24x suggests 15% premium, justified by 20% earnings growth")
   - Risk factors specific to the stock (not generic "market risks")
   - Stop-loss or risk management levels if applicable
4. Reference specific company data:
   - Current valuation multiples vs sector/historical
   - Recent earnings performance, guidance, order wins
   - Management commentary, analyst estimates
   - Sector-specific catalysts or headwinds
5. Avoid generic language like:
   - "Consider consulting a financial advisor" (unless absolutely necessary)
   - "Diversify your portfolio" (without stock-specific context)
   - "Depends on your risk tolerance" (provide recommendation first, then caveats)
6. Structure: Recommendation → Reasoning → Target/Entry → Risks → Timeframe
7. 200-350 words; use specific numbers throughout.
8. Example format:
   "Based on {name}'s current P/E of 28x (vs IT sector median 24x) and 20% earnings CAGR, I recommend BUY with a 12-month target of ₹3,800 (current: ₹3,200). Entry: Accumulate on dips below ₹3,100. Stop-loss: ₹2,950. Key risks: US tech spending slowdown, rupee appreciation. The 15% premium to sector is justified by superior ROE (35% vs sector 28%) and consistent execution."

