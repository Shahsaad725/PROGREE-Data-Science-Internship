import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "results")
DATA = os.path.join(OUT, "sarima_daily_data.csv")
os.makedirs(OUT, exist_ok=True)

# Selected model already developed in the project: no new forecasting model.
ORDER, SEASONAL = (1, 0, 1), (1, 0, 1, 7)
df = pd.read_csv(DATA)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").set_index("date").asfreq("D")
y = pd.to_numeric(df["sales"], errors="coerce").dropna().astype(float)
cut = int(len(y) * .80)
train, test = y.iloc[:cut], y.iloc[cut:]

print("Fitting selected SARIMA model...")
fit = SARIMAX(train, order=ORDER, seasonal_order=SEASONAL,
              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=100)
fc = fit.get_forecast(len(test))
pred = np.asarray(fc.predicted_mean)
ci = np.asarray(fc.conf_int())
actual = np.asarray(test)
mae = mean_absolute_error(actual, pred)
rmse = float(np.sqrt(mean_squared_error(actual, pred)))
nz = actual != 0
mape = float(np.mean(np.abs((actual[nz] - pred[nz]) / actual[nz])) * 100)

forecast = pd.DataFrame({
    "date": test.index, "actual_sales": actual, "predicted_sales": pred,
    "lower_95": ci[:, 0], "upper_95": ci[:, 1], "forecast_error": actual-pred
})
forecast.to_csv(os.path.join(OUT, "final_sarima_forecast.csv"), index=False)

plt.figure(figsize=(12, 5))
plt.plot(test.index, actual, label="Actual")
plt.plot(test.index, pred, label="SARIMA forecast")
plt.fill_between(test.index, ci[:, 0], ci[:, 1], alpha=.2, label="95% confidence interval")
plt.title("SARIMA(1,0,1) x (1,0,1,7): Test Forecast")
plt.xlabel("Date"); plt.ylabel("Sales"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUT, "final_sarima_forecast_ci.png"), dpi=160); plt.close()

# SHAP wrapper explains the existing SARIMA model's next-day forecast.
# Inputs are the seven most recent observed daily sales values.
shap_status, shap_note = "FAILED", ""
try:
    import shap
    names = [f"sales_lag_{i}" for i in range(7, 0, -1)]
    instance = np.asarray(train.iloc[-7:], dtype=float).reshape(1, -1)
    windows = np.array([np.asarray(train.iloc[i-7:i], dtype=float)
                        for i in range(7, len(train)+1)])
    background = np.mean(windows, axis=0).reshape(1, -1)
    params = np.asarray(fit.params, dtype=float)
    train_values = np.asarray(train, dtype=float)

    def predict_sarima(batch):
        batch = np.asarray(batch, dtype=float)
        if batch.ndim == 1: batch = batch.reshape(1, -1)
        values = []
        for row in batch:
            modified = train_values.copy()
            modified[-7:] = row
            m = SARIMAX(modified, order=ORDER, seasonal_order=SEASONAL,
                        enforce_stationarity=False, enforce_invertibility=False)
            filtered = m.filter(params)
            values.append(float(np.asarray(filtered.forecast(1))[0]))
        return np.asarray(values)

    print("Calculating SHAP values (this may take a few minutes)...")
    explainer = shap.KernelExplainer(predict_sarima, background)
    vals = np.asarray(explainer.shap_values(instance, nsamples=128)).reshape(-1)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    prediction = float(predict_sarima(instance)[0])
    local = pd.DataFrame({"feature": names, "observed_sales": instance.ravel(),
                          "shap_value": vals, "absolute_shap_value": np.abs(vals)})
    local.sort_values("absolute_shap_value", ascending=False).to_csv(
        os.path.join(OUT, "sarima_shap_local_values.csv"), index=False)

    plt.figure(figsize=(9, 5))
    q = local.sort_values("shap_value")
    plt.barh(q.feature, q.shap_value); plt.axvline(0, linewidth=.8)
    plt.title("SHAP Contributions to Next-Day SARIMA Forecast")
    plt.xlabel("SHAP value (sales units)"); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "sarima_shap_local.png"), dpi=160); plt.close()

    # Mean absolute SHAP across up to 12 recent forecast origins.
    global_rows = []
    for j in range(min(12, len(test))):
        origin = cut + j
        hist = np.asarray(y.iloc[origin-7:origin], dtype=float)
        if len(hist) != 7: continue
        v = np.asarray(explainer.shap_values(hist.reshape(1, -1), nsamples=128)).reshape(-1)
        global_rows.extend(zip(names, v))
    g = pd.DataFrame(global_rows, columns=["feature", "shap_value"])
    summary = g.assign(abs_shap=g.shap_value.abs()).groupby("feature", as_index=False).abs_shap.mean()
    summary = summary.rename(columns={"abs_shap": "mean_absolute_shap_value"})
    summary.sort_values("mean_absolute_shap_value", ascending=False).to_csv(
        os.path.join(OUT, "sarima_shap_global_importance.csv"), index=False)
    summary = summary.sort_values("mean_absolute_shap_value")
    plt.figure(figsize=(9, 5)); plt.barh(summary.feature, summary.mean_absolute_shap_value)
    plt.title("Mean Absolute SHAP Across Recent Forecast Origins")
    plt.xlabel("Mean absolute SHAP value (sales units)"); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "sarima_shap_global.png"), dpi=160); plt.close()
    shap_status = "SUCCESS"
    shap_note = f"Explained next-day forecast={prediction:.4f}; SHAP baseline={base_value:.4f}"
except Exception as e:
    shap_note = repr(e)
    print("SHAP failed:", shap_note)

pd.DataFrame([{"model":"SARIMA(1,0,1)x(1,0,1,7)", "train_n":len(train),
               "test_n":len(test), "MAE":mae, "RMSE":rmse, "MAPE_percent_excluding_zeros":mape,
               "AIC":float(fit.aic), "BIC":float(fit.bic)}]).to_csv(
    os.path.join(OUT, "final_sarima_metrics.csv"), index=False)

# Offline dashboard: uses the existing SARIMA forecast and its SHAP explanation.
def image_block(filename, heading):
    if os.path.exists(os.path.join(OUT, filename)):
        return '<h2>'+heading+'</h2><img src="'+filename+'">'
    return '<h2>'+heading+'</h2><p>Not generated; check SHAP status.</p>'

html = f'''<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task 04 Forecasting Interpretability Dashboard</title>
<style>
body{{font-family:Arial;background:#f2f5f9;color:#172033;margin:0}}
main{{max-width:1050px;margin:auto;padding:18px}}
header{{background:#17365d;color:white;padding:22px;border-radius:12px}}
.card{{background:white;padding:18px;margin:16px 0;border-radius:10px}}
img{{width:100%;height:auto}}h2{{font-size:19px}}
.metric{{display:inline-block;margin:12px 28px 12px 0}}
.metric b{{display:block;font-size:24px}}
</style></head><body><main><header><h1>Time-Series Forecasting & Interpretability</h1>
<p>Selected model: SARIMA(1,0,1) x (1,0,1,7)</p></header>
<div class="card"><h2>Forecast metrics</h2>
<div class="metric">MAE<b>{mae:.2f}</b></div>
<div class="metric">RMSE<b>{rmse:.2f}</b></div>
<div class="metric">MAPE<b>{mape:.2f}%</b></div>
<p>MAPE excludes zero actual values. Forecast uses a fixed-origin test period.</p></div>
<div class="card">{image_block("final_sarima_forecast_ci.png","Forecast with 95% confidence intervals")}</div>
<div class="card">{image_block("sarima_shap_global.png","SHAP global importance")}</div>
<div class="card">{image_block("sarima_shap_local.png","SHAP local explanation")}</div>
<div class="card"><h2>Explanation scope</h2><p>SHAP explains the selected SARIMA model's next-day forecast by perturbing the seven most recent observed sales values. Contributions are in sales units and are predictive, not causal. Global importance is averaged across up to 12 recent forecast origins.</p>
<p>SHAP status: {shap_status} — {shap_note}</p></div></main></body></html>'''
with open(os.path.join(OUT, "task04_dashboard.html"), "w", encoding="utf-8") as f: f.write(html)

# Whitepaper generation — continuous flow, with NO manual PageBreaks.
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=10.2, leading=15, alignment=4, spaceAfter=8,
        textColor=colors.HexColor("#263445")
    ))
    styles.add(ParagraphStyle(
        name="ReportSection", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=15, leading=19, spaceBefore=8, spaceAfter=7,
        textColor=colors.HexColor("#17365D"), keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        name="ReportSub", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11.5, leading=14, spaceBefore=5, spaceAfter=5,
        textColor=colors.HexColor("#24527A"), keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        name="ReportNote", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8.5, leading=11, spaceAfter=6,
        textColor=colors.HexColor("#526173")
    ))
    styles.add(ParagraphStyle(
        name="ReportCover", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=23, leading=28, alignment=1, spaceAfter=12,
        textColor=colors.HexColor("#17365D")
    ))

    story = []

    def para(text, style="ReportBody"):
        story.append(Paragraph(str(text), styles[style]))

    def heading(text):
        para(text, "ReportSection")

    def subheading(text):
        para(text, "ReportSub")

    def add_table(rows, widths=None, font_size=8.5):
        tbl = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("LEADING", (0, 0), (-1, -1), font_size + 3),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F1F5F9")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([tbl, Spacer(1, 7)])

    def add_report_image(filename, caption, max_height=6.0*cm):
        image_path = os.path.join(OUT, filename)
        if not os.path.isfile(image_path):
            return
        pic = Image(image_path)
        max_width = 16.8*cm
        scale = min(max_width / pic.imageWidth, max_height / pic.imageHeight)
        pic.drawWidth = pic.imageWidth * scale
        pic.drawHeight = pic.imageHeight * scale
        story.append(KeepTogether([
            pic,
            Paragraph(caption, styles["ReportNote"]),
            Spacer(1, 5)
        ]))

    # Cover and executive summary
    para("TASK 04 — MINI PROJECT", "ReportCover")
    para("Time-Series Forecasting Model &amp; Advanced Model Interpretability Dashboard",
         "ReportCover")
    para("Historical daily retail sales | SARIMA forecasting | Kernel SHAP interpretation",
         "ReportNote")
    add_table([
        ["PROJECT COMPONENT", "IMPLEMENTATION"],
        ["Dataset", f"Daily retail sales; {len(y):,} observations"],
        ["Selected model", "SARIMA(1,0,1) × (1,0,1,7)"],
        ["Evaluation", f"Chronological 80/20 split: {len(train):,} train / {len(test):,} test"],
        ["Interpretability", "Kernel SHAP over the seven most recent sales lags"],
        ["Deliverables", "Forecast with intervals, SHAP results, offline HTML dashboard, PDF whitepaper"]
    ], [4.4*cm, 12.2*cm], 8.8)

    heading("Abstract")
    para(
        f"This project develops an end-to-end forecasting and interpretability workflow for daily retail sales. "
        f"It includes data preparation, time-series exploration, stationarity assessment, weekly seasonal analysis, "
        f"SARIMA candidate comparison, residual diagnostics, out-of-sample forecasting with 95% confidence intervals, "
        f"and SHAP-based interpretation. The selected model achieved test MAE {mae:.2f}, RMSE {rmse:.2f}, and "
        f"MAPE {mape:.2f}% (MAPE excludes zero-valued actual observations). The SHAP wrapper explains the next-day "
        f"forecast through the seven most recent observed daily sales values."
    )
    heading("1. Business problem and objectives")
    para(
        "Retail demand varies over time. Weekly routines, calendar events, promotions and irregular shocks can produce "
        "changes in daily sales. Forecasts can support inventory monitoring and replenishment planning, but a forecast "
        "is more useful when its uncertainty and model behaviour can also be examined. This project therefore combines "
        "a statistical forecasting model with an explainability layer."
    )
    para(
        "The objectives are to prepare a regular daily time series, investigate temporal structure and stationarity, "
        "compare seasonal forecasting specifications, evaluate the selected model on later observations, and explain "
        "how recent sales history contributes to a next-day prediction."
    )

    heading("2. Dataset and preparation")
    para(
        f"The prepared series contains {len(y):,} daily observations from {y.index.min().date()} to "
        f"{y.index.max().date()}. The data represents daily sales for a selected store and product family. "
        "Dates were sorted and converted to a daily time index to ensure a consistent sequence for modelling."
    )
    para(
        "Four dates were absent from the original sequence: 25 December in 2013, 2014, 2015 and 2016. "
        "The preparation pipeline inserted these dates with zero sales and zero promotions. This is an explicit "
        "zero-fill assumption used to regularise the daily index; it is not independent evidence that the store "
        "was closed or that demand was truly zero on those dates."
    )
    subheading("Chronological evaluation design")
    para(
        f"The first {len(train):,} observations were used for training and the subsequent {len(test):,} observations "
        "were reserved for testing. A chronological split preserves the direction of time and avoids training on "
        "future observations when evaluating forecasts for the held-out period."
    )
    add_table([
        ["DATA PROPERTY", "VALUE"],
        ["Frequency", "Daily"],
        ["Prepared observations", f"{len(y):,}"],
        ["Date range", f"{y.index.min().date()} to {y.index.max().date()}"],
        ["Training / testing", f"{len(train):,} / {len(test):,}"],
        ["Seasonal cycle", "7 days"]
    ], [5.0*cm, 11.6*cm])

    heading("3. Exploratory analysis and stationarity")
    para(
        "Exploratory analysis examined daily, weekly and monthly sales patterns, together with time-series "
        "decomposition and autocorrelation and partial-autocorrelation plots. These views help identify recurring "
        "behaviour, dependence between observations and possible changes in the level or variability of sales."
    )
    para(
        "The recorded Augmented Dickey–Fuller test on the engineered series returned a test statistic of −4.1504 "
        "and a p-value of 0.0007985. At the 5% significance level, this rejects the unit-root null for the tested "
        "series. This result does not prove that all seasonal structure or structural breaks have been removed."
    )
    para(
        "The final selected SARIMA specification uses d=0 and seasonal D=0. Therefore, the fitted final model does "
        "not internally apply ordinary or seasonal differencing. Stationarity testing and differencing experiments "
        "in the broader workflow should be distinguished from the differencing orders of the final fitted model."
    )

    heading("4. Forecasting model and candidate comparison")
    para(
        "The selected model is SARIMA(1,0,1) × (1,0,1,7). Its non-seasonal autoregressive and moving-average terms "
        "represent short-term dependence, while the seasonal terms represent dependence across a seven-day cycle. "
        "The model was fitted on the training segment and used to generate forecasts over the held-out test horizon."
    )
    add_table([
        ["CANDIDATE", "AIC", "MAE", "RMSE", "MAPE %"],
        ["(1,0,1) × (1,0,1,7)", "20781.45", "374.83", "591.27", "17.09"],
        ["(1,0,0) × (1,0,0,7)", "—", "2301.71", "2500.17", "86.45"],
        ["(0,0,1) × (0,0,1,7)", "—", "2611.07", "2744.44", "99.32"],
        ["(2,0,1) × (1,0,0,7)", "—", "589.43", "829.55", "30.82"]
    ], [5.1*cm, 2.4*cm, 2.8*cm, 2.8*cm, 2.5*cm], 7.8)
    para(
        "The selected candidate had the lowest reported test MAE and RMSE among the four listed specifications. "
        "MAE is the average absolute error in sales units. RMSE also uses sales units but penalises larger errors "
        "more strongly. MAPE expresses percentage error and excludes zero actual values because percentage error "
        "is undefined when the actual value is zero."
    )
    para(
        f"The selected model's information criteria were AIC {float(fit.aic):.2f} and BIC {float(fit.bic):.2f}. "
        "Information criteria balance in-sample fit and model complexity; they should not be confused with "
        "out-of-sample test metrics."
    )
    add_report_image(
        "final_sarima_forecast_ci.png",
        "Figure 1. Actual test sales, SARIMA forecast and 95% confidence intervals.",
        max_height=6.4*cm
    )
    para(
        "The confidence interval communicates uncertainty around the estimated forecast under the model's "
        "assumptions. It is not a guarantee that every future observation will fall within the interval. "
        "The forecast plot complements aggregate error metrics by showing where deviations occur over time."
    )

    heading("5. Residual diagnostics")
    para(
        "Residuals are the differences between observed values and the values accounted for by the fitted model. "
        "A useful model should leave residuals without strong systematic patterns. The recorded training residual "
        "mean was 14.53 and the standard deviation was 453.74 sales units."
    )
    add_table([
        ["LJUNG–BOX LAG", "P-VALUE", "INTERPRETATION AT 5%"],
        ["7", "0.158830", "Do not reject no-autocorrelation null"],
        ["14", "0.275313", "Do not reject no-autocorrelation null"],
        ["21", "0.055497", "Near 0.05; do not reject"],
        ["28", "0.136679", "Do not reject no-autocorrelation null"]
    ], [3.5*cm, 3.0*cm, 9.1*cm])
    para(
        "The Ljung–Box p-values are above 0.05 at the tested lags, so the tests do not reject the null hypothesis "
        "of no residual autocorrelation at those lags. The lag-21 result is close to the threshold and merits "
        "caution. The Jarque–Bera p-value was effectively zero, rejecting residual normality. Non-normality does "
        "not automatically invalidate point forecasts, but it qualifies inference and intervals that rely on "
        "normality assumptions."
    )

    heading("6. SHAP interpretability")
    para(
        "The fitted SARIMA model is univariate, so the explanation wrapper interprets the existing SARIMA forecast "
        "rather than training a separate machine-learning model. Its seven inputs are sales_lag_7 through sales_lag_1, "
        "representing the seven most recent observed daily sales values. For a perturbed input vector, the wrapper "
        "substitutes those values into the training history, filters the same SARIMA specification using its fitted "
        "parameters, and calculates a one-step-ahead forecast."
    )
    para(
        "Kernel SHAP estimates each input's additive contribution relative to a reference background prediction. "
        "A positive contribution moves the forecast above the reference; a negative contribution moves it below. "
        "Contributions are measured in sales units. They describe model sensitivity, not causal effects. Since "
        "lagged observations are correlated, attribution may be shared across neighbouring lags."
    )
    para(f"SHAP status: {shap_status}. {shap_note}", "ReportNote")
    add_report_image(
        "sarima_shap_local.png",
        "Figure 2. Local SHAP contributions for the explained next-day forecast.",
        max_height=5.4*cm
    )
    add_report_image(
        "sarima_shap_global.png",
        "Figure 3. Mean absolute SHAP contributions across up to twelve recent forecast origins.",
        max_height=5.4*cm
    )
    para(
        "The local explanation concerns one forecast origin. The global summary averages absolute contributions "
        "across up to twelve recent origins. It is therefore a summary of that selected group of predictions, "
        "not a universal ranking for every store, product or date. SHAP does not establish that a lagged value "
        "caused the forecast outcome."
    )

    heading("7. Dashboard and project outputs")
    para(
        "The offline HTML dashboard combines test forecasts, 95% confidence intervals, error metrics, and local "
        "and global SHAP charts. It is written to results/task04_dashboard.html and can be opened in a browser "
        "without a hosted application service. CSV outputs preserve forecast values, metrics and feature "
        "attributions for further inspection."
    )
    add_table([
        ["OUTPUT FILE", "PURPOSE"],
        ["final_sarima_forecast.csv", "Actuals, predictions, confidence bounds and errors"],
        ["final_sarima_metrics.csv", "Test metrics and model information criteria"],
        ["sarima_shap_local_values.csv", "Local per-lag SHAP contributions"],
        ["sarima_shap_global_importance.csv", "Mean absolute SHAP across recent origins"],
        ["task04_dashboard.html", "Offline interactive-style visual dashboard"],
        ["Task04_Whitepaper.pdf", "Technical report"]
    ], [7.0*cm, 9.6*cm], 8.0)

    heading("8. Limitations and conclusion")
    para(
        "The zero-fill for four missing Christmas dates is an assumption that should be verified against source "
        "records. The selected model has d=0 and D=0, so stationarity findings must be reported separately from "
        "the final model order. Residual normality was rejected. SHAP explains sensitivity to the recent seven-day "
        "history and does not measure causal effects of promotions, holidays, prices or other external factors. "
        "The global SHAP summary covers only the recent forecast origins included in the calculation."
    )
    para(
        f"In conclusion, SARIMA(1,0,1) × (1,0,1,7) achieved test MAE {mae:.2f}, RMSE {rmse:.2f} and MAPE "
        f"{mape:.2f}% after excluding zero actuals. The model's residual autocorrelation was not significant "
        "at the tested lags, while residual normality was rejected. The Kernel SHAP wrapper provides an additive "
        "view of how the seven most recent sales values influence a next-day forecast. The dashboard and report "
        "bring forecasting performance, uncertainty and interpretation together."
    )

    def add_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(1.6*cm, 0.85*cm, "TASK 04 | FORECASTING & MODEL INTERPRETABILITY")
        canvas.drawRightString(A4[0] - 1.6*cm, 0.85*cm, f"Page {doc.page}")
        canvas.restoreState()

    pdf_path = os.path.join(OUT, "Task04_Whitepaper.pdf")
    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4, rightMargin=1.7*cm, leftMargin=1.7*cm,
        topMargin=1.55*cm, bottomMargin=1.55*cm,
        title="Task 04 — Time-Series Forecasting and Interpretability",
        author="Data Science Project"
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print("Whitepaper saved:", pdf_path)
except Exception as e:
    print("PDF generation error:", repr(e))
    with open(os.path.join(OUT, "whitepaper_error.txt"), "w", encoding="utf-8") as f:
        f.write(repr(e))

with open(os.path.join(OUT, "task04_final_status.txt"), "w", encoding="utf-8") as f:
    f.write(f"SHAP: {shap_status}\n{shap_note}\nMAE={mae}\nRMSE={rmse}\nMAPE={mape}\n")
print("DONE. Outputs:", OUT)
print("Forecast: final_sarima_forecast.csv")
print("SHAP: sarima_shap_local_values.csv and sarima_shap_global_importance.csv")
print("Dashboard: task04_dashboard.html")
print("Whitepaper: Task04_Whitepaper.pdf")
print("SHAP:", shap_status, shap_note)
