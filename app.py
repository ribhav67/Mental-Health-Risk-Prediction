# Flask application entry point for Mental Health Risk Prediction
from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__, template_folder='templates', static_folder='static', static_url_path='/static')

# Load the model and scaler
try:
    model = joblib.load("models/model.pkl")
except:
    # Fallback: Create a simple model for demo purposes
    model = None


def _band_from_expected(expected_risk: float) -> int:
    if expected_risk < 1.0:
        return 0
    if expected_risk < 1.7:
        return 1
    return 2


def _to_yes_no(value, default="No"):
    if value is None:
        return default

    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"yes", "y", "true", "1"}:
            return "Yes"
        if v in {"no", "n", "false", "0"}:
            return "No"
        try:
            return "Yes" if float(v) > 0 else "No"
        except ValueError:
            return default

    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        try:
            return "Yes" if float(value) > 0 else "No"
        except Exception:
            return default

    return default


def _age_group(age: float) -> str:
    try:
        if age is None or not np.isfinite(float(age)):
            return "adult"
        age = float(age)
    except Exception:
        return "adult"

    if age < 13:
        return "child"
    if age < 18:
        return "teen"
    if age < 25:
        return "young_adult"
    if age < 65:
        return "adult"
    return "senior"


def _safe_float(value, default: float) -> float:
    try:
        if value is None:
            return default
        v = float(value)
        if not np.isfinite(v):
            return default
        return v
    except Exception:
        return default


def _minutes_to_yes_no(minutes, threshold_minutes: float = 10.0) -> str:
    m = _safe_float(minutes, 0.0)
    return "Yes" if m >= threshold_minutes else "No"


def _age_group_rule_adjustment(
    *,
    age: float,
    daily_screen_time_hours: float,
    social_interactions_per_week: float,
    exercise_frequency: str,
    meditation_minutes_per_day: float,
    caffeine_intake_daily: str,
    bmi_category: str,
    has_chronic_condition: str,
) -> float:
    """Small additive adjustment to expected risk based on age-group norms.

    This is a heuristic layer to make predictions feel more realistic and stable.
    It is not clinical guidance.
    """

    group = _age_group(age)
    adjustment = 0.0

    # Screen time (age-group sensitive)
    st = daily_screen_time_hours
    if group in {"child"}:
        if st > 4:
            adjustment += 0.6
        elif st > 2:
            adjustment += 0.3
    elif group in {"teen"}:
        if st > 6:
            adjustment += 0.6
        elif st > 3:
            adjustment += 0.3
    elif group in {"young_adult", "adult"}:
        if st > 8:
            adjustment += 0.5
        elif st > 5:
            adjustment += 0.25
    else:  # senior
        if st > 6:
            adjustment += 0.45
        elif st > 4:
            adjustment += 0.2

    # Social interactions (very low tends to be a risk signal)
    si = social_interactions_per_week
    if si < 2:
        adjustment += 0.35
    elif si < 4:
        adjustment += 0.15

    # Exercise frequency
    ef = (exercise_frequency or "").strip()
    if ef == "Daily":
        adjustment -= 0.1
    elif ef == "1-2x/week":
        adjustment += 0.15

    # Meditation minutes (treat meaningful practice as protective)
    med_mins = meditation_minutes_per_day
    if med_mins >= 20:
        adjustment -= 0.1
    elif med_mins <= 0:
        adjustment += 0.1

    # Caffeine (age-group sensitive)
    caf = (caffeine_intake_daily or "").strip()
    if group in {"child", "teen"}:
        if caf == "4+ cups":
            adjustment += 0.6
        elif caf == "2-3 cups":
            adjustment += 0.3
    else:
        if caf == "4+ cups":
            adjustment += 0.25
        elif caf == "2-3 cups":
            adjustment += 0.1

    # BMI category (very rough signal)
    bmi = (bmi_category or "").strip()
    if bmi in {"Underweight", "Obese"}:
        adjustment += 0.2
    elif bmi == "Overweight":
        adjustment += 0.1

    # Chronic condition
    if has_chronic_condition == "Yes":
        adjustment += 0.2

    # Keep the rule layer modest
    return float(np.clip(adjustment, -0.4, 0.8))


def _age_group_rule_adjustment_with_reasons(
    *,
    age: float,
    daily_screen_time_hours: float,
    social_interactions_per_week: float,
    exercise_frequency: str,
    meditation_minutes_per_day: float,
    caffeine_intake_daily: str,
    bmi_category: str,
    has_chronic_condition: str,
) -> tuple[float, list[dict]]:
    group = _age_group(age)
    adjustment = 0.0
    reasons = []

    def add(delta: float, factor: str, detail: str):
        nonlocal adjustment
        adjustment += float(delta)

        reasons.append(
            {
                "factor": factor,
                "delta": float(delta),
                "direction": (
                    "increase" if delta > 0 else "decrease" if delta < 0 else "neutral"
                ),
                "detail": detail,
            }
        )

    # =========================================================
    # ADVANCED BEHAVIORAL REFINEMENT LAYER (interaction-aware)
    #
    # Why combinations matter more than isolated factors:
    # - Individual habits are noisy signals (e.g., high screen time can be work,
    #   entertainment, or social connection).
    # - Co-occurring patterns (e.g., high screen + low social + low exercise)
    #   are more reliably associated with burnout-like lifestyle strain.
    #
    # Why severe isolation can dominate weaker wellness habits:
    # - Even when protective routines exist, very low social engagement can
    #   overwhelm those benefits in day-to-day emotional support and resilience.
    #
    # The ML model remains the PRIMARY predictor. This layer only refines
    # contextual realism and explainability using modest, clipped adjustments.
    # =========================================================

    st = _safe_float(daily_screen_time_hours, 0.0)
    si = _safe_float(social_interactions_per_week, 0.0)
    med_mins = _safe_float(meditation_minutes_per_day, 0.0)
    ef = (exercise_frequency or "").strip()
    caf = (caffeine_intake_daily or "").strip()
    bmi = (bmi_category or "").strip()

    severe_isolation = si < 2
    very_low_social = si < 3
    excessive_screen = st > 10
    high_screen = st > 8
    low_exercise = ef == "1-2x/week"
    high_caffeine = caf in {"2-3 cups", "4+ cups"}

    # Dominant patterns suppress overlapping signals to avoid double-counting.
    # This keeps the ML model primary while still reporting detected patterns.
    dominant_mode = False
    if group == "senior" and severe_isolation:
        add(
            3.0,
            "Dominant_Risk_Factor",
            "Severe social isolation identified as dominant risk factor",
        )
        dominant_mode = True
    elif severe_isolation and excessive_screen:
        add(
            3.0,
            "Behavioral_Interaction",
            "Severe isolation combined with excessive screen exposure",
        )
        dominant_mode = True
    elif si <= 0:
        add(
            2.5,
            "Dominant_Risk_Factor",
            "Near-zero social interaction can dominate other lifestyle factors",
        )
        dominant_mode = True

    # =========================================================
    # BEHAVIORAL INTERACTION ANALYSIS
    #
    # Certain combinations of behaviors are more significant
    # than isolated factors alone.
    #
    # This layer models compound behavioral risk patterns.
    # =========================================================

    def add_pattern(primary_delta: float, factor: str, detail: str, *, dominated_delta: float = 0.0):
        if dominant_mode:
            add(
                dominated_delta,
                factor,
                f"{detail} (pattern detected; dominated by severe isolation)",
            )
        else:
            add(primary_delta, factor, detail)

    major_pattern_applied = bool(dominant_mode)

    # Digital burnout pattern
    digital_burnout = (
        st > 9
        and si < 3
        and ef == "1-2x/week"
        and caf in {"2-3 cups", "4+ cups"}
    )
    if digital_burnout:
        delta = 3.0 if not major_pattern_applied else 1.0
        add_pattern(
            delta,
            "Lifestyle_Pattern",
            "Digital burnout behavioral pattern detected",
            dominated_delta=0.0,
        )
        if not dominant_mode and delta >= 2.0:
            major_pattern_applied = True

    # Teen overload pattern
    teen_overload = (group == "teen" and caf == "4+ cups" and st > 7)
    if teen_overload:
        delta = 2.5 if not major_pattern_applied else 1.0
        add_pattern(
            delta,
            "Behavioral_Interaction",
            "Teen behavioral overload pattern detected",
            dominated_delta=0.0,
        )
        if not dominant_mode and delta >= 2.0:
            major_pattern_applied = True

    # Young adult burnout lifestyle
    young_adult_burnout = (group == "young_adult" and st > 10 and ef == "1-2x/week")
    if young_adult_burnout:
        delta = 2.0 if not major_pattern_applied else 1.0
        add_pattern(
            delta,
            "Behavioral_Interaction",
            "Sedentary high-screen-time lifestyle pattern",
            dominated_delta=0.0,
        )
        if not dominant_mode and delta >= 2.0:
            major_pattern_applied = True

    # Wellness contradiction pattern
    wellness_contradiction = (med_mins >= 30 and st > 10 and si < 2)
    if wellness_contradiction:
        delta = 2.0 if not major_pattern_applied else 1.0
        add_pattern(
            delta,
            "Behavioral_Consistency",
            "Protective habits are outweighed by severe lifestyle imbalance",
            dominated_delta=0.0,
        )
        if not dominant_mode and delta >= 2.0:
            major_pattern_applied = True

    # Protective wellness cluster
    protective_cluster = (si > 8 and ef == "Daily" and med_mins >= 20)

    # Balanced healthy lifestyle
    balanced_lifestyle = (
        st < 5
        and si > 6
        and ef in {"Daily", "3-5x/week"}
        and caf not in {"4+ cups"}
    )
    if balanced_lifestyle:
        add_pattern(
            -2.5,
            "Lifestyle_Consistency",
            "Balanced healthy lifestyle pattern detected",
            dominated_delta=-1.0,
        )
        major_pattern_applied = True
    elif protective_cluster:
        add_pattern(
            -2.0,
            "Behavioral_Interaction",
            "Strong protective wellness lifestyle pattern",
            dominated_delta=-1.0,
        )

    # Protective factor weakening (when severe patterns dominate)
    # If severe isolation / excessive screen-time is present, protective clusters
    # can be meaningfully weakened in real-world functioning.
    if severe_isolation and excessive_screen and (protective_cluster or balanced_lifestyle):
        add_pattern(
            1.0,
            "Protective_Factor_Weakening",
            "Severe isolation with excessive screen exposure can weaken protective routines",
            dominated_delta=0.0,
        )

    # Additional burnout-like stimulation overload (adult/young adult)
    stimulation_overload = (
        group in {"young_adult", "adult"}
        and excessive_screen
        and low_exercise
        and caf == "4+ cups"
    )
    if stimulation_overload:
        delta = 2.5 if not major_pattern_applied else 1.0
        add_pattern(
            delta,
            "Lifestyle_Pattern",
            "Stimulation overload pattern (high screen + very high caffeine + low exercise)",
            dominated_delta=0.0,
        )
        if not dominant_mode and delta >= 2.0:
            major_pattern_applied = True

    # Contradiction analysis: protective signal present but stress load still high
    contradiction_analysis = (ef == "Daily" and high_screen and very_low_social and high_caffeine)
    if contradiction_analysis:
        add_pattern(
            1.0,
            "Contradiction_Analysis",
            "Exercise present, but combined stimulation and low social engagement may outweigh benefits",
            dominated_delta=0.0,
        )

    # Behavioral escalation chain
    risk_chain_score = 0
    if st > 8:
        risk_chain_score += 1
    if si < 3:
        risk_chain_score += 1
    if ef == "1-2x/week":
        risk_chain_score += 1
    if caf == "4+ cups":
        risk_chain_score += 1
    if has_chronic_condition == "Yes":
        risk_chain_score += 1

    if risk_chain_score >= 3:
        delta = 3.0 if not major_pattern_applied else 1.0
        add_pattern(
            delta,
            "Behavioral_Escalation",
            "Multiple interconnected lifestyle risk factors detected",
            dominated_delta=0.0,
        )
        if not dominant_mode and delta >= 2.0:
            major_pattern_applied = True

    # ---------------------------------------------------------
    # Age-sensitive behavioral scoring (used when no major pattern dominates)
    # ---------------------------------------------------------

    if not major_pattern_applied:
        # Screen time sensitivity varies by age group
        if group == "child":
            if st > 4:
                add(1.0, "Daily_Screen_Time_Hours", "High screen time for a child")
            elif st > 2:
                add(0.5, "Daily_Screen_Time_Hours", "Moderately elevated screen time for a child")
        elif group == "teen":
            if st > 7:
                add(1.0, "Daily_Screen_Time_Hours", "High screen exposure for a teen")
            elif st > 5:
                add(0.5, "Daily_Screen_Time_Hours", "Moderately elevated screen exposure for a teen")
        elif group == "young_adult":
            if st > 9:
                add(1.0, "Daily_Screen_Time_Hours", "Very high daily screen exposure")
            elif st > 7:
                add(0.5, "Daily_Screen_Time_Hours", "Elevated daily screen exposure")
        elif group == "adult":
            if st > 8:
                add(1.0, "Daily_Screen_Time_Hours", "High daily screen exposure")
            elif st > 6:
                add(0.5, "Daily_Screen_Time_Hours", "Moderately elevated daily screen exposure")
        elif group == "senior":
            if st > 6:
                add(1.0, "Daily_Screen_Time_Hours", "High screen exposure for a senior")

        # Social engagement (age-sensitive weighting)
        if group == "teen":
            if severe_isolation:
                add(1.0, "Social_Interactions_Per_Week", "Very low social interaction for a teen")
            elif si < 5:
                add(0.5, "Social_Interactions_Per_Week", "Reduced social interaction for a teen")
        elif group in {"young_adult", "adult"}:
            if severe_isolation:
                add(1.0, "Social_Interactions_Per_Week", "Low social interaction")
        elif group == "senior":
            if severe_isolation:
                add(1.0, "Social_Interactions_Per_Week", "Very low social engagement")
            elif si < 4:
                add(0.5, "Social_Interactions_Per_Week", "Low social engagement")

        if si > 10:
            add(-1.0, "Social_Interactions_Per_Week", "Strong social engagement may be protective")

        # Exercise
        if ef == "Daily":
            add(-1.0, "Exercise_Frequency", "Regular exercise supports mental wellness")
        elif ef == "3-5x/week":
            add(-0.75, "Exercise_Frequency", "Frequent exercise may reduce stress")
        elif ef == "1-2x/week":
            add(1.0, "Exercise_Frequency", "Low exercise frequency")

        # Meditation
        if med_mins >= 30:
            add(-1.5, "Meditation_Practice", "Consistent meditation may reduce stress")
        elif med_mins >= 15:
            add(-0.75, "Meditation_Practice", "Moderate meditation practice")
        elif med_mins <= 0:
            add(1.0, "Meditation_Practice", "No stress-management activity detected")

        # Caffeine
        if group in {"child", "teen"}:
            if caf == "4+ cups":
                add(1.5, "Caffeine_Intake_Daily", "High caffeine intake for this age group")
            elif caf == "2-3 cups":
                add(1.0, "Caffeine_Intake_Daily", "Moderately high caffeine intake for this age group")
        else:
            if caf == "4+ cups":
                add(1.0, "Caffeine_Intake_Daily", "High caffeine intake")
            elif caf == "2-3 cups":
                add(0.5, "Caffeine_Intake_Daily", "Moderately elevated caffeine intake")

        # Chronic condition
        if has_chronic_condition == "Yes":
            add(1.0, "Has_Chronic_Condition", "Chronic condition may contribute to stress burden")

        # BMI (kept modest)
        if bmi in {"Underweight", "Obese"}:
            add(0.5, "BMI_Category", "BMI category may contribute to health-related stress")
        elif bmi == "Overweight":
            add(0.25, "BMI_Category", "BMI category may slightly elevate wellness risk")

    # ---------------------------------------------------------
    # FINAL CLIPPING
    # ---------------------------------------------------------

    clipped = float(np.clip(adjustment, -3.0, 3.0))

    if clipped != float(adjustment):

        reasons.append(
            {
                "factor": "rule_layer",
                "delta": float(clipped - float(adjustment)),
                "direction": "neutral",
                "detail": "Adjustment clipped to maintain stability",
            }
        )

    return clipped, reasons


def _patient_explanation_summary(
    *,
    age_group: str,
    confidence: float,
    uncertain: bool,
    rule_reasons: list[dict],
) -> str:
    parts = [f"Age group: {age_group}."]
    parts.append(f"Model confidence: {confidence:.2f}.")
    if uncertain:
        parts.append("Marked uncertain; treat as an estimate.")
    if rule_reasons:
        top = sorted(rule_reasons, key=lambda r: abs(float(r.get("delta", 0.0))), reverse=True)[:3]
        factors = ", ".join(f"{r.get('factor')} ({r.get('delta'):+.2f})" for r in top)
        parts.append(f"Main heuristic drivers: {factors}.")
    parts.append("Not medical advice.")
    return " ".join(parts)

@app.route("/")
def home():
    """Render the main dashboard"""
    return render_template('index.html')

@app.route("/predict", methods=["POST"])
def predict():
    """API endpoint for risk prediction"""
    try:
        data = request.json

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON payload"}), 400

        # Dataset 3 feature schema
        age = _safe_float(data.get("Age", 30), 30.0)
        screen_time = _safe_float(data.get("Daily_Screen_Time_Hours", 5), 5.0)
        social_interactions = _safe_float(data.get("Social_Interactions_Per_Week", 3), 3.0)

        gender = str(data.get("Gender", "Prefer not to say"))
        occupation = str(data.get("Occupation", "Student"))
        exercise_frequency = str(data.get("Exercise_Frequency", "1-2x/week"))
        caffeine_intake = str(data.get("Caffeine_Intake_Daily", "1 cup"))
        bmi_category = str(data.get("BMI_Category", "Normal"))

        meditation_minutes = _safe_float(data.get("Meditation_Practice", 0), 0.0)
        meditation_practice = _minutes_to_yes_no(meditation_minutes, threshold_minutes=10.0)
        has_chronic_condition = _to_yes_no(data.get("Has_Chronic_Condition", "No"), default="No")

        if model is not None:
            row = {
                "Age": age,
                "Gender": gender,
                "Occupation": occupation,
                "Daily_Screen_Time_Hours": screen_time,
                "Exercise_Frequency": exercise_frequency,
                "Social_Interactions_Per_Week": social_interactions,
                "Meditation_Practice": meditation_practice,
                "Caffeine_Intake_Daily": caffeine_intake,
                "BMI_Category": bmi_category,
                "Has_Chronic_Condition": has_chronic_condition,
            }
            X = pd.DataFrame([row])

            # Prefer probability-based smoothing to avoid brittle argmax jumps
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]

                # Use the model's class ordering for robust expected-risk calculation
                classes = getattr(model, "classes_", np.array([0, 1, 2]))
                try:
                    class_values = np.asarray(classes, dtype=float)
                except Exception:
                    class_values = np.array([0.0, 1.0, 2.0], dtype=float)
                expected_risk = float(np.dot(proba, class_values))

                # Stable per-class probabilities for Low/Medium/High
                prob_by_class = {int(c): float(p) for c, p in zip(classes, proba)}
                p_low = float(prob_by_class.get(0, 0.0))
                p_med = float(prob_by_class.get(1, 0.0))
                p_high = float(prob_by_class.get(2, 0.0))

                rule_adjustment, rule_reasons = _age_group_rule_adjustment_with_reasons(
                    age=age,
                    daily_screen_time_hours=screen_time,
                    social_interactions_per_week=social_interactions,
                    exercise_frequency=exercise_frequency,
                    meditation_minutes_per_day=meditation_minutes,
                    caffeine_intake_daily=caffeine_intake,
                    bmi_category=bmi_category,
                    has_chronic_condition=has_chronic_condition,
                )

                adjusted_expected_risk = float(np.clip(expected_risk + rule_adjustment, 0.0, 2.0))

                # Base band from the model only
                base_risk_level = _band_from_expected(expected_risk)

                # Band mapping (do not "default" upward/downward when uncertain)
                risk_level = _band_from_expected(adjusted_expected_risk)

                # Don't let a tiny heuristic tweak flip the band.
                rule_flipped_band = False
                if risk_level != base_risk_level and abs(rule_adjustment) < 0.5:
                    risk_level = base_risk_level
                    rule_flipped_band = True

                confidence = float(max(p_low, p_med, p_high))
                uncertain = confidence < 0.60 or rule_flipped_band

                explanation = _patient_explanation_summary(
                    age_group=_age_group(age),
                    confidence=confidence,
                    uncertain=bool(uncertain),
                    rule_reasons=rule_reasons,
                )

                return (
                    jsonify(
                        {
                            "risk_level": int(risk_level),
                            "expected_risk": expected_risk,
                            "adjusted_expected_risk": adjusted_expected_risk,
                            "rule_adjustment": rule_adjustment,
                            "base_risk_level": int(base_risk_level),
                            "rule_flipped_band": bool(rule_flipped_band),
                            "age_group": _age_group(age),
                            "probabilities": [p_low, p_med, p_high],
                            "confidence": confidence,
                            "uncertain": bool(uncertain),
                            "explanation": explanation,
                            "rule_reasons": rule_reasons,
                            "behavioral_analysis_enabled": True,
                        }
                    ),
                    200,
                )

            pred = model.predict(X)[0]
            return jsonify({"risk_level": int(pred)}), 200

        # Fallback heuristic (used only if the saved model can't be loaded)
        risk_score = 0
        if screen_time > 8:
            risk_score += 1
        if social_interactions < 2:
            risk_score += 1
        if meditation_practice == "No":
            risk_score += 1
        if has_chronic_condition == "Yes":
            risk_score += 1
        if exercise_frequency in {"1-2x/week"}:
            risk_score += 1
        if caffeine_intake in {"4+ cups"}:
            risk_score += 1
        if bmi_category in {"Underweight", "Obese"}:
            risk_score += 1
        if age > 50 or age < 18:
            risk_score += 1


# Normalizing age ranges to be more practical for a real world application
        if risk_score >= 5:
            risk_level = 2
        elif risk_score >= 2:
            risk_level = 1
        else:
            risk_level = 0

        

        return jsonify({"risk_level": int(risk_level)}), 200
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)


# this is a random comment
# i like icecreams
#hello ??????

