import unittest

import numpy as np
import pandas as pd

from market_context import _flow_features, _macro_feature_row, build_market_context


class MarketContextTests(unittest.TestCase):
    def frame(self, dates, offset=0):
        x=np.arange(len(dates),dtype=float)+100+offset
        return pd.DataFrame({"Open":x,"High":x+1,"Low":x-1,"Close":x,
                            "Volume":np.arange(len(dates),dtype=float)+1000},index=dates)

    def test_korean_macro_alignment_excludes_same_date_us_close(self):
        dates=pd.date_range("2025-01-01",periods=35,freq="D")
        macro={"KOSPI":self.frame(dates),"SP500":self.frame(dates,1000),
               "SOX":self.frame(dates,2000),"VIX":self.frame(dates,3000),
               "USDKRW":self.frame(dates,4000)}
        kr=_macro_feature_row(dates[30],"KOSPI",macro)
        us=_macro_feature_row(dates[30],"SOXL",macro)
        # Values available only on the signal date do not affect the Korean as-of row.
        macro2={**macro,"SP500":macro["SP500"].copy()}
        macro2["SP500"].loc[dates[30],"Close"]=macro2["SP500"].loc[dates[30],"Close"]*2
        changed=_macro_feature_row(dates[30],"KOSPI",macro2)
        self.assertAlmostEqual(kr["sp500_return_20d_pct"],changed["sp500_return_20d_pct"])

    def test_us_signal_uses_strict_prior_sox_close(self):
        dates=pd.bdate_range("2025-01-01",periods=35)
        sox=self.frame(dates,2000)
        before=_macro_feature_row(dates[-1],"US",{"SOX":sox})
        changed=sox.copy();changed.loc[dates[-1],"Close"]*=3
        after=_macro_feature_row(dates[-1],"US",{"SOX":changed})
        self.assertAlmostEqual(before["market_index_return_20d_pct"],after["market_index_return_20d_pct"])

    def test_missing_flows_stay_nan_and_are_not_fabricated_as_zero(self):
        dates=pd.bdate_range("2025-01-01",periods=45);prices=self.frame(dates)
        flows=pd.DataFrame({"foreign_net_shares":np.r_[np.nan*np.ones(15),np.arange(30)-15],
                            "institution_net_shares":np.r_[np.nan*np.ones(15),np.arange(30)[::-1]-15]},index=dates)
        values=_flow_features(prices,flows)
        self.assertTrue(values["foreign_flow_5d_to_turnover"].iloc[:15].isna().all())
        self.assertTrue(values["institution_flow_20d_to_turnover"].iloc[:34].isna().any())
        self.assertEqual(values["flow_data_available"].iloc[0],0.0)
        self.assertGreater(values["flow_data_available"].nunique(),2)
        agreement=values["flow_direction_agreement"].dropna()
        self.assertTrue(set(agreement.unique()).issubset({-1.0,0.0,1.0}))
        self.assertFalse((values["foreign_buy_streak"].dropna()==0).all())
        changed=flows.copy();changed.iloc[-1,:]=1e12
        unchanged_before=_flow_features(prices,changed)
        pd.testing.assert_series_equal(values["foreign_flow_5d_to_turnover"].iloc[:-1],
            unchanged_before["foreign_flow_5d_to_turnover"].iloc[:-1])

    def test_cross_section_ranks_exclude_unlisted_rows_and_report_counts(self):
        dates=pd.bdate_range("2024-01-01",periods=80)
        frames={"A":self.frame(dates),"B":self.frame(dates[20:],offset=10)}
        context=build_market_context(frames,{},"KOSPI")
        day=str(dates[18].date());later=str(dates[40].date())
        self.assertNotIn(day,context["features"]["B"])
        self.assertEqual(context["features"]["A"][day]["xs_turnover20_rank_sample_n"],1)
        self.assertEqual(context["features"]["A"][later]["xs_return20_rank_sample_n"],2)
        self.assertEqual(context["features"]["B"][later]["xs_return20_rank_sample_n"],2)

    def test_model_feature_names_for_high52_correlation_and_gap_are_populated(self):
        dates=pd.bdate_range("2023-01-01",periods=100)
        frame=self.frame(dates)
        context=build_market_context({"A":frame},{},"KOSPI")
        row=context["features"]["A"][str(dates[-1].date())]
        for key in ("high52_distance_pct","price_volume_corr20","signal_gap_pct"):
            self.assertIn(key,row)
            self.assertTrue(np.isfinite(row[key]))

    def test_regime_and_cohort_flow_features_are_point_in_time(self):
        dates=pd.bdate_range("2020-01-01",periods=320);cut=dates[300]
        frames={"A":self.frame(dates),"B":self.frame(dates,offset=40)}
        macro={key:self.frame(dates,1000*i) for i,key in enumerate(("KOSPI","VIX","VIX3M","USDKRW","US10Y","SP500","SOX"),1)}
        flows={ticker:pd.DataFrame({"foreign_net_shares":np.sin(np.arange(len(dates)))+p,
                                    "institution_net_shares":np.cos(np.arange(len(dates)))-p},index=dates)
               for p,ticker in enumerate(frames)}
        full=build_market_context(frames,macro,"KOSPI",flows)
        trunc={ticker:frame.loc[:cut] for ticker,frame in frames.items()}
        trunc_macro={key:frame.loc[:cut] for key,frame in macro.items()}
        trunc_flows={ticker:frame.loc[:cut] for ticker,frame in flows.items()}
        cut_context=build_market_context(trunc,trunc_macro,"KOSPI",trunc_flows)
        day=str(cut.date())
        keys=("market_volatility_percentile_250","market_volatility_shock_5d_pct",
              "market_volatility_shock_5_60","vix_term_slope_pct","vix_change_20d_pct",
              "us10y_change_20d_pp","us10y_z60","usdkrw_volatility_20d_pct",
              "usdkrw_ma20_gap_pct","sox_minus_sp500_return_20d_pct",
              "cohort_foreign_buy_breadth_5","cohort_foreign_buy_breadth_20",
              "cohort_foreign_net_buy_streak","cohort_foreign_net_to_turnover_20",
              "cohort_institution_buy_breadth_5","cohort_institution_buy_breadth_20",
              "cohort_institution_net_buy_streak","cohort_institution_net_to_turnover_20")
        for ticker in frames:
            whole=full["features"][ticker][day];early=cut_context["features"][ticker][day]
            for key in keys:
                self.assertAlmostEqual(whole[key],early[key],places=9,msg=f"{ticker} {key}")

    def test_us_yield_and_vix_term_read_the_prior_us_session(self):
        dates=pd.bdate_range("2024-01-01",periods=40)
        macro={"KOSPI":self.frame(dates),"VIX":self.frame(dates,100),
               "VIX3M":self.frame(dates,200),"US10Y":self.frame(dates,300)}
        base=_macro_feature_row(dates[-1],"KOSPI",macro)
        same={"VIX3M":macro["VIX3M"].copy(),"US10Y":macro["US10Y"].copy()}
        same["VIX3M"].loc[dates[-1],"Close"]=same["VIX3M"].loc[dates[-1],"Close"]*3
        same["US10Y"].loc[dates[-1],"Close"]=same["US10Y"].loc[dates[-1],"Close"]+2
        changed=_macro_feature_row(dates[-1],"KOSPI",{**macro,**same})
        self.assertAlmostEqual(base["vix_term_slope_pct"],changed["vix_term_slope_pct"])
        self.assertAlmostEqual(base["us10y_change_20d_pp"],changed["us10y_change_20d_pp"])
        prior={"VIX3M":macro["VIX3M"].copy(),"US10Y":macro["US10Y"].copy()}
        prior["VIX3M"].loc[dates[-2],"Close"]=prior["VIX3M"].loc[dates[-2],"Close"]*2
        prior["US10Y"].loc[dates[-2],"Close"]=prior["US10Y"].loc[dates[-2],"Close"]-1
        use_prior=_macro_feature_row(dates[-1],"KOSPI",{**macro,**prior})
        self.assertNotAlmostEqual(base["vix_term_slope_pct"],use_prior["vix_term_slope_pct"])
        self.assertNotAlmostEqual(base["us10y_change_20d_pp"],use_prior["us10y_change_20d_pp"])

    def test_missing_new_macro_series_stay_nan(self):
        dates=pd.bdate_range("2024-01-01",periods=40)
        row=_macro_feature_row(dates[-1],"KOSPI",{"KOSPI":self.frame(dates),"VIX":self.frame(dates,100)})
        for key in ("vix_term_slope_pct","us10y_change_20d_pp","us10y_z60","usdkrw_volatility_20d_pct"):
            self.assertTrue(np.isnan(row[key]),key)

    def test_cohort_flow_breadth_uses_only_reported_sessions(self):
        dates=pd.bdate_range("2024-01-01",periods=40)
        frames={"A":self.frame(dates),"B":self.frame(dates,offset=30),"C":self.frame(dates,offset=60)}
        flows={
            "A":pd.DataFrame({"foreign_net_shares":np.ones(len(dates)),
                               "institution_net_shares":np.ones(len(dates))},index=dates),
            # B reports only the last day, with a negative foreign flow.
            "B":pd.DataFrame({"foreign_net_shares":np.r_[np.full(len(dates)-1,np.nan),-5.],
                               "institution_net_shares":np.r_[np.full(len(dates)-1,np.nan),-5.]},index=dates),
        }
        context=build_market_context(frames,{},"KOSPI",flows)
        rows=context["features"]["A"]
        self.assertTrue(np.isnan(rows[str(dates[0].date())]["cohort_foreign_buy_breadth_5"]))
        last=rows[str(dates[-1].date())]
        # One buying name every day; the last day adds one selling name, so the
        # five-day mean is (4*1 + 0.5)/5 and the twenty-day mean (19*1 + 0.5)/20.
        self.assertAlmostEqual(last["cohort_foreign_buy_breadth_5"],.9)
        self.assertAlmostEqual(last["cohort_foreign_buy_breadth_20"],.975)
        # C never reported a flow, so it must not count as neutral buying.
        self.assertIn("cohort_foreign_buy_breadth_5",context["features"]["C"][str(dates[-1].date())])
        months=rows[str(dates[5].date())]
        self.assertAlmostEqual(months["cohort_foreign_buy_breadth_5"],1.0)
        self.assertTrue(np.isnan(months["cohort_foreign_net_to_turnover_20"]))

    def test_cohort_flow_breadth_is_absent_without_flows(self):
        dates=pd.bdate_range("2024-01-01",periods=40)
        context=build_market_context({"A":self.frame(dates)},{},"KOSPI")
        row=context["features"]["A"][str(dates[-1].date())]
        for key in ("cohort_foreign_buy_breadth_5","cohort_foreign_net_buy_streak",
                    "cohort_institution_buy_breadth_5","cohort_institution_net_to_turnover_20"):
            self.assertTrue(np.isnan(row[key]),key)

    def test_fixed_risk_rule_distinguishes_off_and_unknown(self):
        dates=pd.bdate_range("2020-01-01",periods=270)
        down=np.linspace(200,100,len(dates))
        index=pd.DataFrame({"Close":down},index=dates)
        vix=pd.DataFrame({"Close":np.r_[np.full(269,15.),50.]},index=dates)
        fx=pd.DataFrame({"Close":np.r_[np.full(len(dates)-21,1300.),np.linspace(1300.,1360.,21)]},index=dates)
        row=_macro_feature_row(dates[-1],"KOSPI",{"KOSPI":index,"VIX":vix,"USDKRW":fx})
        self.assertEqual(row["market_regime"],"RISK_OFF")
        unknown=_macro_feature_row(dates[0],"KOSPI",{})
        self.assertEqual(unknown["market_regime"],"UNKNOWN")
        self.assertTrue(np.isnan(unknown["market_risk_off"]))
        self.assertTrue(np.isnan(unknown["market_risk_on"]))


if __name__=="__main__":unittest.main()
