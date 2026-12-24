"""Statistical calculations for Student M Statistic.
Uses SciPy and statsmodels; calculations are separated from UI code.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf


def descriptive_stats(series):
    x = pd.to_numeric(series, errors="coerce").dropna()
    n = len(x)
    if not n:
        return pd.DataFrame(columns=["Statistic", "Value"])
    counts = x.value_counts()
    mode = "No mode" if counts.max() == 1 else ", ".join(f"{v:g}" for v in x.mode())
    vals = [
        ("Count (n)", n), ("Mean", x.mean()), ("Median", x.median()), ("Mode", mode),
        ("Minimum", x.min()), ("Maximum", x.max()), ("Range", x.max()-x.min()),
        ("Q1", x.quantile(.25)), ("Q3", x.quantile(.75)),
        ("IQR", x.quantile(.75)-x.quantile(.25)),
        ("Sample variance", x.var(ddof=1) if n > 1 else np.nan),
        ("Sample SD", x.std(ddof=1) if n > 1 else np.nan),
        ("Skewness", x.skew() if n > 2 and x.nunique() > 1 else np.nan),
        ("Excess kurtosis", x.kurt() if n > 3 and x.nunique() > 1 else np.nan),
    ]
    return pd.DataFrame(vals, columns=["Statistic", "Value"])


def frequency_table(series):
    counts = series.value_counts(dropna=False)
    out = counts.rename_axis("Category").reset_index(name="Frequency")
    out["Percent"] = 100*out["Frequency"]/out["Frequency"].sum()
    return out


def _alternative_tail(statistic, alternative, cdf, sf):
    if alternative == "greater":
        return float(sf(statistic))
    if alternative == "less":
        return float(cdf(statistic))
    return float(2*min(cdf(statistic), sf(statistic)))


def _critical(dist, alpha, alternative):
    if alternative == "greater":
        return float(dist.ppf(1-alpha))
    if alternative == "less":
        return float(dist.ppf(alpha))
    return (float(dist.ppf(alpha/2)), float(dist.ppf(1-alpha/2)))


def _decision(p, alpha):
    return "Reject H₀" if p <= alpha else "Fail to reject H₀"


def one_sample_z(data, mu0, sigma, alternative="two-sided", alpha=.05):
    x = pd.to_numeric(pd.Series(data), errors="coerce").dropna().to_numpy()
    if len(x) < 1 or sigma <= 0:
        raise ValueError("At least one observation and a positive known population SD are required.")
    z = (x.mean()-mu0)/(sigma/np.sqrt(len(x)))
    p = _alternative_tail(z, alternative, stats.norm.cdf, stats.norm.sf)
    crit = _critical(stats.norm, alpha, alternative)
    region = (f"z < {crit:.4f}" if alternative=="less" else
              f"z > {crit:.4f}" if alternative=="greater" else
              f"z < {crit[0]:.4f} or z > {crit[1]:.4f}")
    return {"test_name":"One-sample Z test", "statistic":float(z), "p_value":p,
            "critical_value":crit, "decision":_decision(p,alpha),
            "critical_region":region,
            "h0":f"μ = {mu0}", "h1":f"μ {'≠' if alternative=='two-sided' else '>' if alternative=='greater' else '<'} {mu0}",
            "interpretation":f"At α={alpha}, the p-value is {'at most' if p<=alpha else 'greater than'} α. " +
             ("There is statistically significant evidence against H₀." if p<=alpha else "There is insufficient evidence to reject H₀.")}


def one_sample_t(data, mu0, alternative="two-sided", alpha=.05):
    x = pd.to_numeric(pd.Series(data), errors="coerce").dropna().to_numpy()
    if len(x) < 2:
        raise ValueError("A one-sample t-test requires at least two valid observations.")
    res = stats.ttest_1samp(x, popmean=mu0, alternative=alternative)
    df = len(x)-1
    dist = stats.t(df)
    crit = _critical(dist, alpha, alternative)
    region = (f"t < {crit:.4f}" if alternative=="less" else
              f"t > {crit:.4f}" if alternative=="greater" else
              f"t < {crit[0]:.4f} or t > {crit[1]:.4f}")
    p=float(res.pvalue)
    return {"test_name":"One-sample t test", "statistic":float(res.statistic), "p_value":p,
            "critical_value":crit, "decision":_decision(p,alpha), "critical_region":region,
            "h0":f"μ = {mu0}", "h1":f"μ {'≠' if alternative=='two-sided' else '>' if alternative=='greater' else '<'} {mu0}",
            "interpretation":f"Degrees of freedom = {df}. " +
             ("Reject H₀ at the selected significance level." if p<=alpha else "Fail to reject H₀ at the selected significance level.")}


def independent_t(a, b, equal_var=False, alternative="two-sided", alpha=.05):
    x=pd.to_numeric(pd.Series(a),errors="coerce").dropna().to_numpy()
    y=pd.to_numeric(pd.Series(b),errors="coerce").dropna().to_numpy()
    if len(x)<2 or len(y)<2: raise ValueError("Each group needs at least two valid observations.")
    res=stats.ttest_ind(x,y,equal_var=equal_var,alternative=alternative)
    dfree=(len(x)+len(y)-2 if equal_var else
           (x.var(ddof=1)/len(x)+y.var(ddof=1)/len(y))**2 /
           ((x.var(ddof=1)/len(x))**2/(len(x)-1)+(y.var(ddof=1)/len(y))**2/(len(y)-1)))
    dist=stats.t(dfree); crit=_critical(dist,alpha,alternative); p=float(res.pvalue)
    region=(f"t < {crit:.4f}" if alternative=="less" else f"t > {crit:.4f}" if alternative=="greater"
            else f"t < {crit[0]:.4f} or t > {crit[1]:.4f}")
    return {"test_name":"Independent two-sample t test (Welch)" if not equal_var else "Pooled independent t test",
            "statistic":float(res.statistic),"p_value":p,"critical_value":crit,
            "decision":_decision(p,alpha),"critical_region":region,
            "h0":"The two population means are equal","h1":"The two population means differ (or follow selected tail)",
            "interpretation":f"Approximate degrees of freedom = {dfree:.2f}. "+("Evidence of a group mean difference." if p<=alpha else "Insufficient evidence of a group mean difference.")}


def paired_t(a,b,alpha=.05):
    pair=pd.concat([pd.to_numeric(pd.Series(a),errors="coerce").reset_index(drop=True),pd.to_numeric(pd.Series(b),errors="coerce").reset_index(drop=True)],axis=1).dropna()
    if len(pair)<2: raise ValueError("At least two complete pairs are required.")
    res=stats.ttest_rel(pair.iloc[:,0],pair.iloc[:,1])
    dfree=len(pair)-1; crit=stats.t.ppf(1-alpha/2,dfree); p=float(res.pvalue)
    return {"test_name":"Paired t test","statistic":float(res.statistic),"p_value":p,
            "critical_value":(-float(crit),float(crit)),"decision":_decision(p,alpha),
            "critical_region":f"|t| > {crit:.4f}","h0":"Mean paired difference = 0",
            "h1":"Mean paired difference ≠ 0",
            "interpretation":"The test analyzes within-pair differences; pairs must be correctly matched."}


def chi_square_gof(observed, alpha=.05):
    obs=np.asarray(observed,dtype=float)
    if len(obs)<2 or np.any(obs<0) or obs.sum()<=0: raise ValueError("Need at least two categories with positive total count.")
    exp=np.repeat(obs.sum()/len(obs),len(obs))
    res=stats.chisquare(obs,f_exp=exp); dfree=len(obs)-1; crit=stats.chi2.ppf(1-alpha,dfree); p=float(res.pvalue)
    return {"test_name":"Chi-square goodness-of-fit (equal expected proportions)",
            "statistic":float(res.statistic),"p_value":p,"critical_value":float(crit),
            "decision":_decision(p,alpha), "critical_region":f"χ² > {crit:.4f}",
            "h0":"Observed category proportions follow equal expected proportions",
            "h1":"At least one category proportion differs",
            "interpretation":"Expected frequencies are equal across categories. Ensure expected counts are sufficiently large."}


def chi_square_independence(a,b,alpha=.05):
    table=pd.crosstab(a,b)
    if table.shape[0]<2 or table.shape[1]<2: raise ValueError("Both variables need at least two observed categories.")
    chi,p,dfree,expected=stats.chi2_contingency(table, correction=False)
    crit=stats.chi2.ppf(1-alpha,dfree)
    return {"test_name":"Chi-square test of independence","statistic":float(chi),
            "p_value":float(p),"critical_value":float(crit),"decision":_decision(float(p),alpha),
            "critical_region":f"χ² > {crit:.4f}","h0":"The two categorical variables are independent",
            "h1":"The two categorical variables are associated",
            "interpretation":f"Contingency table size {table.shape[0]}×{table.shape[1]}. Check expected cell counts; small expected counts may require an exact/Monte Carlo method."}


def one_way_anova(groups,alpha=.05):
    vals=[np.asarray(g,dtype=float) for g in groups if len(g)>0]
    if len(vals)<2 or any(len(g)<2 for g in vals): raise ValueError("ANOVA requires at least two groups and at least two observations per group.")
    res=stats.f_oneway(*vals); dfn=len(vals)-1; dfd=sum(map(len,vals))-len(vals)
    crit=stats.f.ppf(1-alpha,dfn,dfd); p=float(res.pvalue)
    return {"test_name":"One-way ANOVA","statistic":float(res.statistic),"p_value":p,
            "critical_value":float(crit),"decision":_decision(p,alpha),
            "critical_region":f"F > {crit:.4f}","h0":"All group population means are equal",
            "h1":"At least one group population mean differs",
            "interpretation":"A significant result indicates at least one mean differs; use suitable post-hoc comparisons to identify which groups."}


def mean_ci(data, level=.95):
    x=pd.to_numeric(pd.Series(data),errors="coerce").dropna().to_numpy()
    if len(x)<2: raise ValueError("At least two observations are required.")
    mean=x.mean(); se=stats.sem(x); q=stats.t.ppf((1+level)/2,len(x)-1)
    return {"estimate":float(mean),"lower":float(mean-q*se),"upper":float(mean+q*se),
            "interpretation":f"A {level:.0%} confidence interval for the population mean, assuming an appropriate sampling design and t-interval conditions."}


def proportion_ci(data,success,level=.95):
    s=data.dropna(); n=len(s)
    if n==0: raise ValueError("No valid observations.")
    count=int((s.astype(str)==str(success)).sum()); p=count/n
    z=stats.norm.ppf((1+level)/2)
    # Wilson score interval
    den=1+z*z/n
    centre=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return {"estimate":float(p),"lower":float(max(0,centre-half)),"upper":float(min(1,centre+half)),
            "interpretation":f"Wilson score {level:.0%} confidence interval for the proportion of rows equal to '{success}'."}


def simulate_sample_means(data,n,reps=1000,seed=123):
    x=np.asarray(data,dtype=float)
    if len(x)<n or n<1: raise ValueError("Sample size must be positive and no larger than source data.")
    rng=np.random.default_rng(seed)
    return np.array([rng.choice(x,size=n,replace=True).mean() for _ in range(reps)])


# Distribution functions
def normal_pdf(x,mu=0,sigma=1): return stats.norm.pdf(x,loc=mu,scale=sigma)
def normal_probability(a,b,mu=0,sigma=1): return float(stats.norm.cdf(b,mu,sigma)-stats.norm.cdf(a,mu,sigma))
def t_pdf(x,df): return stats.t.pdf(x,df)
def t_two_tail(t,df): return float(2*stats.t.sf(abs(t),df))
def binom_pmf(k,n,p): return stats.binom.pmf(k,n,p)
def binom_cdf(k,n,p): return float(stats.binom.cdf(k,n,p))
def poisson_pmf(k,mu): return stats.poisson.pmf(k,mu)
def poisson_cdf(k,mu): return float(stats.poisson.cdf(k,mu))
def exponential_pdf(x,rate): return stats.expon.pdf(x,scale=1/rate)
def exponential_cdf(x,rate): return float(stats.expon.cdf(x,scale=1/rate))
def uniform_pdf(x,a,b): return stats.uniform.pdf(x,loc=a,scale=b-a)
def uniform_probability(a,b,low,high):
    return float(max(0,min(b,high)-max(a,low))/(high-low))
def chi2_pdf(x,df): return stats.chi2.pdf(x,df)
def chi2_sf(x,df): return float(stats.chi2.sf(x,df))
def f_pdf(x,d1,d2): return stats.f.pdf(x,d1,d2)
def f_sf(x,d1,d2): return float(stats.f.sf(x,d1,d2))


def ols_regression(df, y, xs):
    cols=[y]+list(xs)
    work=df[cols].apply(pd.to_numeric,errors="coerce").dropna()
    if len(work)<=len(xs)+1: raise ValueError("Not enough complete observations for the selected predictors.")
    X=sm.add_constant(work[list(xs)],has_constant="add")
    model=sm.OLS(work[y],X).fit()
    coef=pd.DataFrame({"Term":model.params.index,"Coefficient":model.params.values,
                       "Std. Error":model.bse.values,"t":model.tvalues.values,
                       "p-value":model.pvalues.values})
    return {"r_squared":float(model.rsquared),"adjusted_r_squared":float(model.rsquared_adj),
            "summary":model.summary().as_text(),"coefficients":coef}
