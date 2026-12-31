use std::collections::BTreeMap;
use survey_core::{
    calibrate, calibrate_replicates, post_stratify, rake, reg_term_test, svycoxph, svyglm, svymean,
    svyolr, svyquantile, svyratio, svytotal, CalibrationMethod, CalibrationOptions, CoxTies,
    DesignRef, GlmFamily, GlmLink, LonelyPsu, OlrLink, QuantileMethod, RakingMargin,
    ReplicateDesign, ReplicateMethod, StageSpec, SurveyDesign, SurveyError, SvyCoxphOptions,
    SvyGlmOptions, SvyOlrOptions,
};

#[test]
fn test_multistage_fpc_and_subpop_exact() {
    // 2 strata, each has 2 PSUs, each PSU has 3 elements (total N_obs = 12).
    // Stage 1 FPC: N_h = 10 PSUs per stratum (f1 = 2/10 = 0.2).
    // Stage 2 FPC: M_c = 6 elements per PSU (f2 = 3/6 = 0.5).
    // Base weights: w_i = (10/2) * (6/3) = 10.0.
    let strata = vec![
        "S1", "S1", "S1", "S1", "S1", "S1", "S2", "S2", "S2", "S2", "S2", "S2",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let psu = vec![
        "P1", "P1", "P1", "P2", "P2", "P2", "P1", "P1", "P1", "P2", "P2", "P2",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let ssu = (0..12).map(|i| format!("E{i}")).collect();
    let fpc1 = vec![10.0; 12];
    let fpc2 = vec![6.0; 12];
    let weights = vec![10.0; 12];

    let design = SurveyDesign::new(
        weights,
        vec![
            StageSpec {
                clusters: Some(psu),
                strata: Some(strata),
                fpc: Some(fpc1),
            },
            StageSpec {
                clusters: Some(ssu),
                strata: None,
                fpc: Some(fpc2),
            },
        ],
        true,
        LonelyPsu::Certainty,
    )
    .expect("valid design");

    assert_eq!(design.degf(), 2); // 4 PSUs - 2 strata = 2

    let y = vec![
        2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0,
    ];
    let tot = svytotal(
        DesignRef::Taylor(&design),
        &[y.as_slice()],
        &["y".to_string()],
        0.95,
    )
    .expect("svytotal");

    // Total = 10 * sum(y) = 10 * 102 = 1020.0
    assert!((tot.estimates[0] - 1020.0).abs() < 1e-10);

    // Closed-form 2-stage variance:
    // PSU totals of (10 * y):
    // S1: P1 = 10*(2+4+6)=120, P2 = 10*(8+10+12)=300 -> (n/(n-1))*sum((z-zbar)^2) = 2 * (90^2 + 90^2) = 32400
    // S2: P1 = 10*(5+7+9)=210, P2 = 10*(11+13+15)=390 -> 32400
    // Stage 1 contribution: (1 - 0.2) * (32400 + 32400) = 0.8 * 64800 = 51840
    // Stage 2 within each PSU (3 elements: 10*y step 20):
    // e.g. [20, 40, 60] -> mean 40 -> (3/2)*(400+0+400)=1200; (1 - 0.5)*1200 = 600 per PSU
    // Total stage 2 across 4 PSUs scaled by f1 = 0.2: 0.2 * 4 * 600 = 480
    // Total variance = 51840 + 480 = 52320 -> SE = sqrt(52320)
    let expected_se = 52320.0f64.sqrt();
    assert!((tot.std_errors[0] - expected_se).abs() < 1e-10);

    // Subpopulation domain check: only first 2 observations of each PSU active
    let mask = vec![
        true, true, false, true, true, false, true, true, false, true, true, false,
    ];
    let sub = design.subpop(mask).expect("subpop");
    assert_eq!(sub.degf(), design.degf()); // Preserves full degf = 2!
    let sub_mean = svymean(
        DesignRef::Taylor(&sub),
        &[y.as_slice()],
        &["y".to_string()],
        0.95,
    )
    .expect("subpop mean");
    assert_eq!(sub_mean.domain_n, 8);
    // [2, 4, 8, 10, 5, 7, 11, 13] -> sum = 60, mean = 7.5
    assert!((sub_mean.estimates[0] - 7.5).abs() < 1e-10);
}

#[test]
fn test_lonely_psu_policies() {
    // Stratum A has 2 PSUs, Stratum B has 1 lonely PSU.
    let strata = vec!["A", "A", "B"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    let psu = vec!["1", "2", "1"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    let w = vec![10.0, 10.0, 10.0];
    let y = vec![2.0, 6.0, 8.0];

    let d_cert = SurveyDesign::new(
        w.clone(),
        vec![StageSpec {
            clusters: Some(psu.clone()),
            strata: Some(strata.clone()),
            fpc: None,
        }],
        true,
        LonelyPsu::Certainty,
    )
    .expect("cert");
    let d_avg = SurveyDesign::new(
        w.clone(),
        vec![StageSpec {
            clusters: Some(psu.clone()),
            strata: Some(strata.clone()),
            fpc: None,
        }],
        true,
        LonelyPsu::Average,
    )
    .expect("avg");
    let d_adj = SurveyDesign::new(
        w,
        vec![StageSpec {
            clusters: Some(psu),
            strata: Some(strata),
            fpc: None,
        }],
        true,
        LonelyPsu::Adjust,
    )
    .expect("adj");

    let t_cert =
        svytotal(DesignRef::Taylor(&d_cert), &[&y], &["y".to_string()], 0.95).expect("t_cert");
    let t_avg =
        svytotal(DesignRef::Taylor(&d_avg), &[&y], &["y".to_string()], 0.95).expect("t_avg");
    let t_adj =
        svytotal(DesignRef::Taylor(&d_adj), &[&y], &["y".to_string()], 0.95).expect("t_adj");

    // Stratum A var = (2/1)*((20-40)^2 + (60-40)^2) = 1600
    assert!((t_cert.vcov[0] - 1600.0).abs() < 1e-10);
    // Average adds 1600 (average of 1 non-lonely stratum) -> 3200
    assert!((t_avg.vcov[0] - 3200.0).abs() < 1e-10);
    // Grand mean of [20, 60, 80] = 160/3; Adjust adds (80 - 160/3)^2 = (80/3)^2 = 711.1111...
    assert!((t_adj.vcov[0] - (1600.0 + (80.0 / 3.0f64).powi(2))).abs() < 1e-10);
}

#[test]
fn test_replicate_brr_fay_jk1_jkn_bootstrap_equivalence() {
    // Balanced 3-stratum, 2-PSU-per-stratum design (6 PSUs, 12 obs):
    // BRR, Fay's BRR, and JKn (without FPC) MUST match Taylor linear total variance EXACTLY!
    let strata = vec![
        "H1", "H1", "H1", "H1", "H2", "H2", "H2", "H2", "H3", "H3", "H3", "H3",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let psu = vec!["1", "1", "2", "2", "1", "1", "2", "2", "1", "1", "2", "2"]
        .into_iter()
        .map(String::from)
        .collect();
    let w = vec![5.0, 5.0, 5.0, 5.0, 8.0, 8.0, 8.0, 8.0, 4.0, 4.0, 4.0, 4.0];
    let y = vec![1.2, 2.3, 4.5, 5.1, 3.0, 3.8, 6.2, 7.1, 2.4, 2.9, 8.0, 9.2];

    let design = SurveyDesign::new(
        w,
        vec![StageSpec {
            clusters: Some(psu),
            strata: Some(strata),
            fpc: None,
        }],
        true,
        LonelyPsu::Certainty,
    )
    .expect("design");

    let taylor =
        svytotal(DesignRef::Taylor(&design), &[&y], &["y".to_string()], 0.95).expect("taylor");

    let rep_brr = ReplicateDesign::from_design(&design, ReplicateMethod::Brr, true).expect("brr");
    let rep_fay = ReplicateDesign::from_design(&design, ReplicateMethod::FayBrr { rho: 0.5 }, true)
        .expect("fay");
    let rep_jkn = ReplicateDesign::from_design(&design, ReplicateMethod::Jkn, true).expect("jkn");

    let res_brr_1 = svytotal(
        DesignRef::Replicate(&rep_brr, Some(1)),
        &[&y],
        &["y".to_string()],
        0.95,
    )
    .expect("brr1");
    let res_brr_mt = svytotal(
        DesignRef::Replicate(&rep_brr, Some(4)),
        &[&y],
        &["y".to_string()],
        0.95,
    )
    .expect("brrmt");
    let res_fay = svytotal(
        DesignRef::Replicate(&rep_fay, None),
        &[&y],
        &["y".to_string()],
        0.95,
    )
    .expect("fay");
    let res_jkn = svytotal(
        DesignRef::Replicate(&rep_jkn, None),
        &[&y],
        &["y".to_string()],
        0.95,
    )
    .expect("jkn");

    assert!((res_brr_1.std_errors[0] - taylor.std_errors[0]).abs() < 1e-10);
    assert!((res_brr_mt.std_errors[0] - res_brr_1.std_errors[0]).abs() < 1e-12);
    assert!((res_fay.std_errors[0] - taylor.std_errors[0]).abs() < 1e-10);
    assert!((res_jkn.std_errors[0] - taylor.std_errors[0]).abs() < 1e-10);

    // Bootstrap (Rao-Wu-Yue-Beaumont) with large R approximates Taylor SE closely and stays positive
    let rep_boot = ReplicateDesign::from_design(
        &design,
        ReplicateMethod::Bootstrap {
            replicates: 1500,
            seed: 42,
        },
        true,
    )
    .expect("boot");
    let res_boot = svytotal(
        DesignRef::Replicate(&rep_boot, None),
        &[&y],
        &["y".to_string()],
        0.95,
    )
    .expect("boot res");
    assert!((res_boot.std_errors[0] - taylor.std_errors[0]).abs() / taylor.std_errors[0] < 0.15);

    // JK1 unstratified check against unstratified Taylor design
    let d_unstrat = SurveyDesign::new(
        design.weights().to_vec(),
        vec![StageSpec {
            clusters: Some(
                vec!["A", "A", "B", "B", "C", "C", "D", "D", "E", "E", "F", "F"]
                    .into_iter()
                    .map(String::from)
                    .collect(),
            ),
            strata: None,
            fpc: None,
        }],
        true,
        LonelyPsu::Certainty,
    )
    .expect("unstrat");
    let t_unstrat = svytotal(
        DesignRef::Taylor(&d_unstrat),
        &[&y],
        &["y".to_string()],
        0.95,
    )
    .expect("t_unstrat");
    let rep_jk1 =
        ReplicateDesign::from_design(&d_unstrat, ReplicateMethod::Jk1, true).expect("jk1");
    let res_jk1 = svytotal(
        DesignRef::Replicate(&rep_jk1, None),
        &[&y],
        &["y".to_string()],
        0.95,
    )
    .expect("r_jk1");
    assert!((res_jk1.std_errors[0] - t_unstrat.std_errors[0]).abs() < 1e-10);
}

#[test]
fn test_calibration_greg_raking_logit_poststratify() {
    let w = vec![10.0, 12.0, 8.0, 15.0, 9.0, 11.0, 14.0, 6.0];
    let strata = vec!["A", "A", "A", "A", "B", "B", "B", "B"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    let design = SurveyDesign::new(
        w,
        vec![StageSpec {
            clusters: None,
            strata: Some(strata),
            fpc: None,
        }],
        true,
        LonelyPsu::Certainty,
    )
    .expect("design");

    // Auxiliary matrix: [1, x]
    let x_col = [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 5.0, 6.0];
    let mut x_mat = Vec::with_capacity(16);
    for &xv in &x_col {
        x_mat.push(1.0);
        x_mat.push(xv);
    }
    let targets = [100.0, 340.0];

    for method in [
        CalibrationMethod::Linear,
        CalibrationMethod::Raking,
        CalibrationMethod::Logit {
            lower: 0.4,
            upper: 2.5,
        },
    ] {
        let cal = calibrate(
            &design,
            &x_mat,
            2,
            &targets,
            None,
            method,
            CalibrationOptions::default(),
        )
        .expect("calibrate");
        let tot = svytotal(
            DesignRef::Taylor(&cal.design),
            &[&[1.0; 8], &x_col],
            &["N".to_string(), "X".to_string()],
            0.95,
        )
        .expect("cal total");
        assert!((tot.estimates[0] - targets[0]).abs() < 1e-7);
        assert!((tot.estimates[1] - targets[1]).abs() < 1e-7);
        // Calibration projection forces exact zero variance on auxiliary totals!
        assert!(tot.std_errors[0] < 1e-8);
        assert!(tot.std_errors[1] < 1e-8);
        if let CalibrationMethod::Logit { lower, upper } = method {
            for &g in &cal.g_weights {
                assert!(g > lower && g < upper);
            }
        }
    }

    // Post-stratification check
    let ps_labels = vec!["G1", "G1", "G1", "G1", "G2", "G2", "G2", "G2"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    let mut ps_targets = BTreeMap::new();
    ps_targets.insert("G1".to_string(), 60.0);
    ps_targets.insert("G2".to_string(), 40.0);
    let ps = post_stratify(&design, &ps_labels, &ps_targets).expect("post_stratify");
    let ones = vec![1.0; 8];
    let ps_tot = svytotal(
        DesignRef::Taylor(&ps.design),
        &[&ones],
        &["N".to_string()],
        0.95,
    )
    .expect("ps_tot");
    assert!((ps_tot.estimates[0] - 100.0).abs() < 1e-10);
    assert!(ps_tot.std_errors[0] < 1e-10);

    // Rake check across 2 margins
    let m1_labels = vec!["M", "F", "M", "F", "M", "F", "M", "F"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    let mut m1_t = BTreeMap::new();
    m1_t.insert("M".to_string(), 52.0);
    m1_t.insert("F".to_string(), 48.0);
    let mut m2_t = BTreeMap::new();
    m2_t.insert("G1".to_string(), 60.0);
    m2_t.insert("G2".to_string(), 40.0);
    let raked = rake(
        &design,
        &[
            RakingMargin {
                labels: m1_labels,
                targets: m1_t,
            },
            RakingMargin {
                labels: ps_labels,
                targets: m2_t,
            },
        ],
        CalibrationOptions::default(),
    )
    .expect("rake");
    let rk_tot = svytotal(
        DesignRef::Taylor(&raked.design),
        &[&ones],
        &["N".to_string()],
        0.95,
    )
    .expect("rk_tot");
    assert!((rk_tot.estimates[0] - 100.0).abs() < 1e-8);
    assert!(rk_tot.std_errors[0] < 1e-8);

    // Replicate recalibration check
    let rep = ReplicateDesign::from_design(&design, ReplicateMethod::Jk1, true).expect("jk1");
    let rep_cal = calibrate_replicates(
        &rep,
        &x_mat,
        2,
        &targets,
        None,
        CalibrationMethod::Linear,
        CalibrationOptions::default(),
    )
    .expect("rep_cal");
    let rep_tot = svytotal(
        DesignRef::Replicate(&rep_cal, None),
        &[&ones, &x_col],
        &["N".to_string(), "X".to_string()],
        0.95,
    )
    .expect("rep_tot");
    assert!(rep_tot.std_errors[0] < 1e-8);
    assert!(rep_tot.std_errors[1] < 1e-8);
}

#[test]
fn test_ratio_and_quantiles() {
    let strata = vec!["1", "1", "1", "1", "2", "2", "2", "2"]
        .into_iter()
        .map(String::from)
        .collect();
    let psu = vec!["a", "b", "c", "d", "a", "b", "c", "d"]
        .into_iter()
        .map(String::from)
        .collect();
    let w = vec![4.0, 6.0, 5.0, 5.0, 8.0, 7.0, 9.0, 6.0];
    let num = vec![10.0, 14.0, 12.0, 18.0, 22.0, 16.0, 24.0, 15.0];
    let den = vec![5.0, 7.0, 6.0, 8.0, 10.0, 8.0, 11.0, 7.0];

    let design = SurveyDesign::new(
        w,
        vec![StageSpec {
            clusters: Some(psu),
            strata: Some(strata),
            fpc: None,
        }],
        true,
        LonelyPsu::Certainty,
    )
    .expect("design");

    let ratio = svyratio(
        DesignRef::Taylor(&design),
        &[&num],
        &[&den],
        &["num/den".to_string()],
        0.95,
    )
    .expect("ratio");
    assert!(ratio.estimates[0] > 1.9 && ratio.estimates[0] < 2.3);
    assert!(ratio.std_errors[0] > 0.0);

    let q_wood = svyquantile(
        DesignRef::Taylor(&design),
        &num,
        &[0.25, 0.5, 0.75],
        QuantileMethod::Woodruff,
        0.95,
    )
    .expect("woodruff");
    let q_exact = svyquantile(
        DesignRef::Taylor(&design),
        &num,
        &[0.25, 0.5, 0.75],
        QuantileMethod::Exact,
        0.95,
    )
    .expect("exact");

    for (ew, ee) in q_wood.entries.iter().zip(&q_exact.entries) {
        assert!((ew.estimate - ee.estimate).abs() < 1e-12);
        assert!(ew.ci_low <= ew.estimate && ew.estimate <= ew.ci_high);
        assert!(ee.ci_low <= ee.estimate && ee.estimate <= ee.ci_high);
    }
}

#[test]
fn test_svyglm_families_rao_scott_svyolr_and_svycoxph() {
    // Construct realistic clustered survey dataset (N = 40, 2 strata, 4 PSUs/stratum)
    let n = 40usize;
    let mut strata = Vec::with_capacity(n);
    let mut psu = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y_gaus = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);
    let mut y_pois = Vec::with_capacity(n);
    let mut y_ord = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);
    let mut event = Vec::with_capacity(n);

    for i in 0..n {
        let st = if i < 20 { "S1" } else { "S2" };
        let pid = format!("P{}", (i % 20) / 5);
        strata.push(st.to_string());
        psu.push(pid);
        w.push(1.0 + ((i % 5) as f64) * 0.4);
        let a = ((i as f64) - 19.5) / 10.0;
        let b = if i % 3 == 0 { 1.0 } else { -0.5 };
        x1.push(a);
        x2.push(b);
        y_gaus.push(2.0 + 1.5 * a - 0.8 * b + ((i % 4) as f64 - 1.5) * 0.3);
        y_bin.push(if a + 0.5 * b > 0.1 { 1.0 } else { 0.0 });
        y_pois.push((1.0 + (0.6 * a + 0.3 * b).exp()).round());
        y_ord.push(if a + 0.4 * b < -0.5 {
            0usize
        } else if a + 0.4 * b < 0.6 {
            1usize
        } else {
            2usize
        });
        time.push(1.0 + ((i * 7) % 13) as f64 * 0.8 + (a + 2.0) * 0.5);
        event.push(i % 4 != 0);
    }

    let design = SurveyDesign::new(
        w,
        vec![StageSpec {
            clusters: Some(psu),
            strata: Some(strata),
            fpc: None,
        }],
        true,
        LonelyPsu::Certainty,
    )
    .expect("design");

    let mut x_glm = Vec::with_capacity(n * 3);
    let mut x_no_int = Vec::with_capacity(n * 2);
    for i in 0..n {
        x_glm.push(1.0);
        x_glm.push(x1[i]);
        x_glm.push(x2[i]);
        x_no_int.push(x1[i]);
        x_no_int.push(x2[i]);
    }
    let names_glm = vec!["(Intercept)".into(), "x1".into(), "x2".into()];
    let names_no_int = vec!["x1".into(), "x2".into()];

    for (fam, y_vec) in [
        (GlmFamily::Gaussian, &y_gaus),
        (GlmFamily::Binomial, &y_bin),
        (GlmFamily::Quasibinomial, &y_bin),
        (GlmFamily::Poisson, &y_pois),
        (GlmFamily::Quasipoisson, &y_pois),
        (GlmFamily::Gamma, &y_pois),
    ] {
        let fit = svyglm(
            DesignRef::Taylor(&design),
            y_vec,
            &x_glm,
            n,
            3,
            &names_glm,
            &SvyGlmOptions {
                family: fam,
                link: None,
                ..SvyGlmOptions::default()
            },
        );
        // The binary outcome is a deterministic threshold on a + 0.5*b.
        if matches!(fam, GlmFamily::Binomial | GlmFamily::Quasibinomial) {
            assert!(matches!(fit, Err(SurveyError::ConvergenceFailure(_))));
            continue;
        }
        let fit = fit.expect("svyglm");
        assert!(fit.coefficients.iter().all(|v| v.is_finite()));
        assert!(fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));

        let wald = reg_term_test(&fit, &[1, 2], false).expect("wald");
        let lrt = reg_term_test(&fit, &[1, 2], true).expect("lrt");
        assert!(wald.f_statistic >= 0.0 && wald.p_value.is_finite());
        assert!(lrt.f_statistic >= 0.0 && lrt.p_value.is_finite());
        assert_eq!(lrt.eigenvalues.len(), 2);
    }

    // svyolr Logistic & Probit
    for link in [OlrLink::Logistic, OlrLink::Probit] {
        let olr_fit = svyolr(
            DesignRef::Taylor(&design),
            &y_ord,
            3,
            &x_no_int,
            n,
            2,
            &names_no_int,
            &SvyOlrOptions {
                link,
                ..SvyOlrOptions::default()
            },
        )
        .expect("svyolr");
        assert!(olr_fit.thresholds[1] > olr_fit.thresholds[0]);
        assert!(olr_fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
    }

    // svycoxph Efron & Breslow
    for ties in [CoxTies::Efron, CoxTies::Breslow] {
        let cox_fit = svycoxph(
            DesignRef::Taylor(&design),
            &time,
            &event,
            None,
            &x_no_int,
            n,
            2,
            &names_no_int,
            &SvyCoxphOptions {
                ties,
                ..SvyCoxphOptions::default()
            },
        )
        .expect("svycoxph");
        assert!(cox_fit.coefficients.iter().all(|v| v.is_finite()));
        assert!(cox_fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
        assert!(cox_fit.log_likelihood >= cox_fit.null_log_likelihood - 1e-12);
    }
}

#[test]
fn test_malformed_and_degenerate_inputs() {
    // Empty weights
    assert!(matches!(
        SurveyDesign::new(vec![], vec![], true, LonelyPsu::Certainty),
        Err(SurveyError::EmptyData(_))
    ));
    // Negative weight
    assert!(matches!(
        SurveyDesign::new(vec![1.0, -2.0], vec![], true, LonelyPsu::Certainty),
        Err(SurveyError::InvalidDesign(_))
    ));
    // Population FPC smaller than sample PSU count
    let err = SurveyDesign::new(
        vec![2.0, 2.0, 2.0],
        vec![StageSpec {
            clusters: Some(vec!["1".into(), "2".into(), "3".into()]),
            strata: Some(vec!["S".into(), "S".into(), "S".into()]),
            fpc: Some(vec![2.0, 2.0, 2.0]),
        }],
        true,
        LonelyPsu::Certainty,
    );
    assert!(matches!(err, Err(SurveyError::InvalidDesign(_))));

    // Invalid logit calibration bounds
    let d = SurveyDesign::new(vec![1.0, 1.0], vec![], true, LonelyPsu::Certainty).expect("d");
    let cal_err = calibrate(
        &d,
        &[1.0, 1.0],
        1,
        &[2.0],
        None,
        CalibrationMethod::Logit {
            lower: 1.2,
            upper: 2.0,
        },
        CalibrationOptions::default(),
    );
    assert!(matches!(cal_err, Err(SurveyError::InvalidSpec(_))));

    // Empty subpop domain
    assert!(matches!(
        d.subpop(vec![false, false]),
        Err(SurveyError::EmptyData(_))
    ));

    // GLM domain out-of-range response
    assert!(matches!(
        svyglm(
            DesignRef::Taylor(&d),
            &[0.5, 1.5],
            &[1.0, 1.0],
            2,
            1,
            &["int".into()],
            &SvyGlmOptions {
                family: GlmFamily::Binomial,
                link: Some(GlmLink::Logit),
                ..SvyGlmOptions::default()
            }
        ),
        Err(SurveyError::InvalidSpec(_))
    ));
}

#[test]
fn test_svyratio_rejects_non_finite_inputs() {
    let d = SurveyDesign::new(vec![1.0, 2.0, 1.5, 2.5], vec![], true, LonelyPsu::Certainty)
        .expect("design");
    let good = [1.0, 2.0, 3.0, 4.0];
    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad = [1.0, bad_val, 3.0, 4.0];
        assert!(matches!(
            svyratio(
                DesignRef::Taylor(&d),
                &[&bad],
                &[&good],
                &["bad/good".to_string()],
                0.95
            ),
            Err(SurveyError::NumericalFailure(_))
        ));
        assert!(matches!(
            svyratio(
                DesignRef::Taylor(&d),
                &[&good],
                &[&bad],
                &["good/bad".to_string()],
                0.95
            ),
            Err(SurveyError::NumericalFailure(_))
        ));
    }
}

#[test]
fn test_svycoxph_zero_weight_tied_events_efron_and_breslow_parity() {
    // 2 strata x 2 PSUs/stratum, 4 obs/PSU = 16 obs, with heavy ties across PSUs.
    // Under JKn and BRR, dropped PSUs receive rw[i] == 0.0.
    // Verify replicate VCE matches manually omitting zero-weight rows on every replicate
    // for both Efron and Breslow ties, with and without delayed entry!
    let strata = vec![
        "S1", "S1", "S1", "S1", "S1", "S1", "S1", "S1", "S2", "S2", "S2", "S2", "S2", "S2", "S2",
        "S2",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    let psu = vec![
        "P1", "P1", "P1", "P1", "P2", "P2", "P2", "P2", "P1", "P1", "P1", "P1", "P2", "P2", "P2",
        "P2",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    let w = vec![
        1.5, 2.0, 1.2, 1.8, 2.1, 1.4, 1.9, 1.6, 1.3, 2.2, 1.7, 1.5, 2.0, 1.1, 1.6, 2.3,
    ];
    // Tied event times across P1 and P2 in both strata
    let time = vec![
        2.0, 2.0, 4.0, 6.0, 2.0, 4.0, 4.0, 7.0, 2.0, 3.0, 6.0, 8.0, 3.0, 4.0, 6.0, 9.0,
    ];
    let entry = vec![
        0.5, 0.2, 0.8, 1.0, 0.4, 0.5, 1.0, 0.2, 0.3, 0.7, 0.5, 1.2, 0.1, 0.9, 0.4, 0.6,
    ];
    let event = vec![
        true, true, false, true, true, true, true, false, true, true, true, false, true, false,
        true, true,
    ];
    let x = vec![
        -1.2, 0.5, 0.8, -0.3, 0.4, -0.9, 1.1, 0.2, -0.7, 1.3, 0.1, -0.5, 0.9, -1.1, 0.6, 1.5,
    ];
    let names = vec!["x".to_string()];

    let design = SurveyDesign::new(
        w,
        vec![StageSpec {
            clusters: Some(psu),
            strata: Some(strata),
            fpc: None,
        }],
        true,
        LonelyPsu::Certainty,
    )
    .expect("design");

    for method in [ReplicateMethod::Jkn, ReplicateMethod::Brr] {
        let rep = ReplicateDesign::from_design(&design, method, true).expect("rep");
        let rep_cols = rep.to_explicit_columns().expect("cols");

        for ties in [CoxTies::Efron, CoxTies::Breslow] {
            for use_entry in [false, true] {
                let ent_opt = if use_entry {
                    Some(entry.as_slice())
                } else {
                    None
                };
                let opts = SvyCoxphOptions {
                    ties,
                    ..SvyCoxphOptions::default()
                };
                let fit_rep = svycoxph(
                    DesignRef::Replicate(&rep, Some(1)),
                    &time,
                    &event,
                    ent_opt,
                    &x,
                    16,
                    1,
                    &names,
                    &opts,
                )
                .expect("fit_rep");

                // Manually fit each replicate with zero-weight rows omitted
                let mut manual_var = 0.0;
                for (r, col) in rep_cols.iter().enumerate() {
                    let keep: Vec<usize> = (0..16).filter(|&i| col[i] > 0.0).collect();
                    let kw: Vec<f64> = keep.iter().map(|&i| col[i]).collect();
                    let kt: Vec<f64> = keep.iter().map(|&i| time[i]).collect();
                    let ke: Vec<bool> = keep.iter().map(|&i| event[i]).collect();
                    let kent: Vec<f64> = keep.iter().map(|&i| entry[i]).collect();
                    let kx: Vec<f64> = keep.iter().map(|&i| x[i]).collect();
                    let kd = SurveyDesign::new(kw, vec![], true, LonelyPsu::Certainty).expect("kd");
                    let kfit = svycoxph(
                        DesignRef::Taylor(&kd),
                        &kt,
                        &ke,
                        if use_entry {
                            Some(kent.as_slice())
                        } else {
                            None
                        },
                        &kx,
                        keep.len(),
                        1,
                        &names,
                        &opts,
                    )
                    .expect("kfit");
                    let diff = kfit.coefficients[0] - fit_rep.coefficients[0];
                    manual_var += rep.scale() * rep.rscales()[r] * diff * diff;
                }
                let manual_se = manual_var.sqrt();
                assert!(
                    (fit_rep.std_errors[0] - manual_se).abs() < 1e-11,
                    "method={method:?} ties={ties:?} entry={use_entry}: rep_se={} manual_se={}",
                    fit_rep.std_errors[0],
                    manual_se
                );
            }
        }
    }
}
