# Return-convention sensitivity

The primary frozen dataset uses simple returns; the cross-asset dataset uses log returns. The existing engine reads return CSVs without conversion. The revised manuscript documents both conventions and evaluates the existing weights under the alternative convention.

The audit script in `02_Code/audit_return_conventions.py` requires the full retained archive, including original frozen prices, returns, and saved portfolio weights. It cannot run on the public repository alone. From the full archive root, run:

```bash
python 02_Code/audit_return_conventions.py --output 06_Return_Convention_Audit
```

This reconstructs stored CPT values, compares convention-specific asset ranks and CPT values, and computes fixed-weight ranking and performance sensitivity. Candidates within 1e-12 of the best CPT value are tied and resolved alphabetically. No models or oracles are refitted; the original estimates remain unchanged. The log-return performance values are proxies and not exact monetary wealth measures. The public repository intentionally does not distribute vendor data or full real-market results; access is subject to the provider's terms.
