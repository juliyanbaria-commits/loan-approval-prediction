import json
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import pandas as pd
import joblib

HERE = Path(__file__).resolve().parent
FEATURES = [
    "Applicant_Income", "Coapplicant_Income", "Credit_Score",
    "Debt_to_Income_Ratio", "Loan_Amount", "Loan_Tenure_Years",
    "Existing_Loans", "Previous_Loan_Defaults", "Payment_History",
    "Employment_Stability_Years", "Monthly_Expenses", "Savings_Balance",
    "EMI_to_Income_Ratio", "Loan_Purpose", "Collateral_Value"
]
NUMERIC_FIELDS = [
    ("Applicant_Income", "Applicant annual income (₹)", "500000"),
    ("Coapplicant_Income", "Co-applicant annual income (₹)", "0"),
    ("Credit_Score", "Credit score (350–850)", "700"),
    ("Debt_to_Income_Ratio", "Debt-to-income ratio (%)", "25"),
    ("Loan_Amount", "Loan amount (₹)", "1000000"),
    ("Loan_Tenure_Years", "Loan tenure (years)", "10"),
    ("Existing_Loans", "Number of existing loans", "1"),
    ("Previous_Loan_Defaults", "Previous loan defaults", "0"),
    ("Employment_Stability_Years", "Employment stability (years)", "4"),
    ("Monthly_Expenses", "Monthly expenses (₹)", "20000"),
    ("Savings_Balance", "Savings balance (₹)", "150000"),
    ("EMI_to_Income_Ratio", "EMI-to-income ratio (%)", "25"),
    ("Collateral_Value", "Collateral value (₹)", "500000"),
]
MODELS = {
    "Decision Tree": joblib.load(HERE / "decision_tree.joblib"),
    "Logistic Regression": joblib.load(HERE / "logistic_regression.joblib")
}
with open(HERE / "model_metrics.json", encoding="utf-8") as f:
    METRICS = json.load(f)

class LoanApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CreditWise Analytics | Loan Approval Prediction")
        self.geometry("1080x760")
        self.minsize(950, 680)
        self.configure(bg="#f3f6fb")
        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        self.style.configure("TNotebook", background="#f3f6fb", borderwidth=0)
        self.style.configure("TNotebook.Tab", padding=(18, 10), font=("Segoe UI", 10, "bold"))
        self.style.configure("TLabel", background="#f3f6fb", font=("Segoe UI", 10))
        self.style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"), foreground="#14213d")
        self.style.configure("Sub.TLabel", foreground="#5c677d")
        self.style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=9)
        self.vars = {}
        self.build_ui()

    def build_ui(self):
        header = tk.Frame(self, bg="#14213d", padx=24, pady=18)
        header.pack(fill="x")
        tk.Label(header, text="CREDITWISE ANALYTICS", bg="#14213d", fg="#8ecae6",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w")
        tk.Label(header, text="Loan Approval Prediction", bg="#14213d", fg="white",
                 font=("Segoe UI", 22, "bold")).pack(anchor="w", pady=(3, 0))
        tk.Label(header, text="Comparing Decision Tree and Logistic Regression",
                 bg="#14213d", fg="#dbe7f3", font=("Segoe UI", 10)).pack(anchor="w")

        note = tk.Label(self, text="EDUCATIONAL DEMONSTRATION • Uses a generated synthetic dataset, not real bank data",
                        bg="#fff3cd", fg="#765b13", font=("Segoe UI", 9, "bold"), pady=8)
        note.pack(fill="x")
        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=18, pady=16)
        self.form_tab = ttk.Frame(tabs, padding=18)
        self.results_tab = ttk.Frame(tabs, padding=18)
        self.metrics_tab = ttk.Frame(tabs, padding=18)
        tabs.add(self.form_tab, text="Applicant Details")
        tabs.add(self.results_tab, text="Prediction Results")
        tabs.add(self.metrics_tab, text="Model Performance")
        self.tabs = tabs
        self.build_form()
        self.build_results()
        self.build_metrics()

    def build_form(self):
        ttk.Label(self.form_tab, text="Applicant information", style="Title.TLabel").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 4))
        ttk.Label(self.form_tab, text="Enter all 15 features used by the two trained models.", style="Sub.TLabel").grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 16))
        for i, (key, label, default) in enumerate(NUMERIC_FIELDS):
            col = 0 if i < 7 else 2
            row = 2 + (i if i < 7 else i-7)
            ttk.Label(self.form_tab, text=label).grid(row=row, column=col, sticky="w", padx=(0, 10), pady=7)
            var = tk.StringVar(value=default)
            self.vars[key] = var
            ttk.Entry(self.form_tab, textvariable=var, width=22).grid(row=row, column=col+1, sticky="ew", pady=7)
        row = 9
        ttk.Label(self.form_tab, text="Payment history").grid(row=row, column=0, sticky="w", pady=7)
        self.vars["Payment_History"] = tk.StringVar(value="Good")
        ttk.Combobox(self.form_tab, textvariable=self.vars["Payment_History"],
                     values=["Poor", "Average", "Good", "Excellent"], state="readonly", width=19).grid(row=row, column=1, sticky="ew")
        ttk.Label(self.form_tab, text="Loan purpose").grid(row=row, column=2, sticky="w", pady=7)
        self.vars["Loan_Purpose"] = tk.StringVar(value="Home")
        ttk.Combobox(self.form_tab, textvariable=self.vars["Loan_Purpose"],
                     values=["Home", "Education", "Vehicle", "Business", "Personal"],
                     state="readonly", width=19).grid(row=row, column=3, sticky="ew")
        for c in range(4):
            self.form_tab.columnconfigure(c, weight=1)
        buttons = ttk.Frame(self.form_tab)
        buttons.grid(row=11, column=0, columnspan=4, sticky="w", pady=22)
        ttk.Button(buttons, text="Predict Loan Status", command=self.predict).pack(side="left", padx=(0, 10))
        ttk.Button(buttons, text="Reset Form", command=self.reset).pack(side="left")
        ttk.Label(self.form_tab, text="Note: DTI and EMI ratio are entered as percentages. Income is annual; expenses are monthly.",
                  style="Sub.TLabel").grid(row=12, column=0, columnspan=4, sticky="w", pady=8)

    def build_results(self):
        ttk.Label(self.results_tab, text="Prediction comparison", style="Title.TLabel").pack(anchor="w")
        ttk.Label(self.results_tab, text="Both models evaluate the same applicant details.", style="Sub.TLabel").pack(anchor="w", pady=(2, 16))
        self.result_area = ttk.Frame(self.results_tab)
        self.result_area.pack(fill="both", expand=True)
        self.result_text = tk.Text(self.result_area, height=16, wrap="word", font=("Segoe UI", 12),
                                   bg="white", fg="#14213d", relief="flat", padx=18, pady=18)
        self.result_text.pack(fill="both", expand=True)
        self.result_text.insert("1.0", "Enter applicant details and click Predict Loan Status.\n\nThis is a classroom prototype. Predictions are not financial advice or actual lending decisions.")
        self.result_text.configure(state="disabled")

    def build_metrics(self):
        ttk.Label(self.metrics_tab, text="Test-set model performance", style="Title.TLabel").pack(anchor="w")
        ttk.Label(self.metrics_tab, text="Metrics calculated from the generated dataset's stratified 80:20 split.",
                  style="Sub.TLabel").pack(anchor="w", pady=(2, 14))
        columns = ("Metric", "Decision Tree", "Logistic Regression")
        tree = ttk.Treeview(self.metrics_tab, columns=columns, show="headings", height=6)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=220, anchor="center")
        for key, label in [("accuracy","Accuracy"),("precision","Precision"),("recall","Recall"),("f1","F1-score"),("roc_auc","ROC-AUC")]:
            tree.insert("", "end", values=(label,
                f'{METRICS["decision_tree"][key]*100:.2f}%' if key != "roc_auc" else f'{METRICS["decision_tree"][key]:.4f}',
                f'{METRICS["logistic_regression"][key]*100:.2f}%' if key != "roc_auc" else f'{METRICS["logistic_regression"][key]:.4f}'))
        tree.pack(fill="x", pady=8)
        cm_frame = ttk.Frame(self.metrics_tab)
        cm_frame.pack(fill="both", expand=True, pady=12)
        for idx, (name, title) in enumerate([("decision_tree","Decision Tree"),("logistic_regression","Logistic Regression")]):
            box = ttk.LabelFrame(cm_frame, text=title, padding=12)
            box.pack(side="left", fill="both", expand=True, padx=8)
            cm = METRICS[name]["confusion_matrix"]
            tk.Label(box, text="Actual rows × Predicted columns\n", font=("Segoe UI", 9), fg="#5c677d").pack()
            tk.Label(box, text=f"              Predicted 0     Predicted 1\nActual 0       {cm[0][0]:<12} {cm[0][1]}\nActual 1       {cm[1][0]:<12} {cm[1][1]}",
                     font=("Consolas", 11), justify="left", bg="white", padx=12, pady=12).pack(fill="x")

    def predict(self):
        try:
            row = {}
            for key, _, _ in NUMERIC_FIELDS:
                value = float(self.vars[key].get().replace(",", "").replace("₹", "").strip())
                if value < 0:
                    raise ValueError(f"{key.replace('_',' ')} cannot be negative.")
                row[key] = value
            row["Payment_History"] = self.vars["Payment_History"].get()
            row["Loan_Purpose"] = self.vars["Loan_Purpose"].get()
            if not 350 <= row["Credit_Score"] <= 850:
                raise ValueError("Credit score must be between 350 and 850.")
            if row["Debt_to_Income_Ratio"] > 100 or row["EMI_to_Income_Ratio"] > 200:
                raise ValueError("Please check the entered ratio values.")
            applicant = pd.DataFrame([row], columns=FEATURES)
            output = []
            for name, model in MODELS.items():
                pred = int(model.predict(applicant)[0])
                probability = float(model.predict_proba(applicant)[0][1])
                status = "APPROVED (1)" if pred == 1 else "REJECTED (0)"
                output.append(f"{name}\nPrediction: {status}\nEstimated approval probability: {probability*100:.1f}%\n")
            text = (
                "LOAN PREDICTION RESULTS\n"
                "======================\n\n" + "\n".join(output) +
                "\nInterpretation:\nThe two models may agree or disagree because they learn different patterns.\n"
                "These outputs are educational predictions from synthetic training data, not a real credit assessment.\n"
                "A human review and real-world validation would be required before any practical use."
            )
            self.result_text.configure(state="normal")
            self.result_text.delete("1.0", "end")
            self.result_text.insert("1.0", text)
            self.result_text.configure(state="disabled")
            self.tabs.select(self.results_tab)
        except Exception as e:
            messagebox.showerror("Invalid input", str(e))

    def reset(self):
        for key, _, default in NUMERIC_FIELDS:
            self.vars[key].set(default)
        self.vars["Payment_History"].set("Good")
        self.vars["Loan_Purpose"].set("Home")

if __name__ == "__main__":
    LoanApp().mainloop()
