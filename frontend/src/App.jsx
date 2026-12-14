
import { useState } from "react";

const API_URL = import.meta.env.DEV
  ? "http://127.0.0.1:8000/predict"
  : "https://ra-predict-api.vercel.app/predict";

const initialForm = {
  age: "",
  gender: "",
  esr: "",
  crp: "",
  rf: "",
  anti_ccp: "",
};

const fields = [
  {
    name: "age",
    label: "Age",
    required: true,
    type: "number",
    min: "18",
    max: "120",
    placeholder: "e.g. 50",
  },
  {
    name: "gender",
    label: "Gender",
    required: true,
    type: "select",
  },
  {
    name: "esr",
    label: "ESR",
    type: "number",
    min: "0",
    placeholder: "Enter ESR",
  },
  {
    name: "crp",
    label: "CRP",
    type: "number",
    min: "0",
    placeholder: "Enter CRP",
  },
  {
    name: "rf",
    label: "RF",
    type: "number",
    min: "0",
    placeholder: "Enter RF",
  },
  {
    name: "anti_ccp",
    label: "Anti-CCP",
    type: "number",
    min: "0",
    placeholder: "Enter Anti-CCP",
  },
];

const metrics = [
  { label: "Accuracy", value: "91.23%" },
  { label: "Balanced accuracy", value: "90.02%" },
  { label: "Precision", value: "77.88%" },
  { label: "Sensitivity", value: "87.72%" },
  { label: "Specificity", value: "92.31%" },
  { label: "ROC-AUC", value: "96.28%" },
  { label: "F1 score", value: "82.51%" },
];

function SectionTitle({ eyebrow, title, description }) {
  return (
    <div className="mb-4">
      {eyebrow && (
        <p className="text-[10px] font-black uppercase tracking-[0.15em] text-gray-500">
          {eyebrow}
        </p>
      )}

      <h2 className="mt-1 text-xl font-black tracking-tight">
        {title}
      </h2>

      {description && (
        <p className="mt-1 text-xs text-gray-600">
          {description}
        </p>
      )}
    </div>
  );
}

function MetricCard({ label, value }) {
  const isWide = label === "F1 score";

  return (
    <div
      className={`border-2 border-black bg-white p-3 shadow-[3px_3px_0px_black] ${
        isWide
          ? "col-span-2 flex items-center justify-between px-5"
          : ""
      }`}
    >
      <p className="text-[10px] font-black uppercase tracking-wide text-gray-600">
        {label}
      </p>

      <p className="text-2xl font-black tracking-tight">
        {value}
      </p>
    </div>
  );
}

function formatPatientSummary(patient) {
  const optionalValue = (value) =>
    value === null ? "Not entered" : value;

  return [
    `Age: ${patient.age}`,
    `Gender: ${patient.gender}`,
    `ESR: ${optionalValue(patient.esr)}`,
    `CRP: ${optionalValue(patient.crp)}`,
    `RF: ${optionalValue(patient.rf)}`,
    `Anti-CCP: ${optionalValue(patient.anti_ccp)}`,
  ].join("  |  ");
}

function App() {
  const [formData, setFormData] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);

  function handleChange(event) {
    const { name, value } = event.target;

    setFormData((previous) => ({
      ...previous,
      [name]: value,
    }));

    setResult(null);
    setError("");
  }

  function createPayload() {
    return {
      age: Number(formData.age),
      gender: formData.gender,
      esr: formData.esr === "" ? null : Number(formData.esr),
      crp: formData.crp === "" ? null : Number(formData.crp),
      rf: formData.rf === "" ? null : Number(formData.rf),
      anti_ccp:
        formData.anti_ccp === ""
          ? null
          : Number(formData.anti_ccp),
    };
  }

  async function handleSubmit(event) {
    event.preventDefault();

    setLoading(true);
    setResult(null);
    setError("");

    const payload = createPayload();

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        const detail = data.detail;

        const message = Array.isArray(detail)
          ? detail.map((item) => item.msg).join(", ")
          : detail || "Prediction request failed.";

        throw new Error(message);
      }

      setResult(data);

      const historyEntry = {
        id: `${Date.now()}-${Math.random()}`,
        timestamp: new Date().toLocaleString(),
        patient: payload,
        result: data,
      };

      setHistory((previous) =>
        [historyEntry, ...previous].slice(0, 10)
      );
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to FastAPI. Check whether the backend is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setFormData(initialForm);
    setResult(null);
    setError("");
  }

  function handleClearHistory() {
    setHistory([]);
  }

  const inputStyle =
    "w-full min-w-0 rounded-none border-2 border-black bg-[#f3efe5] px-3 py-2.5 text-sm font-semibold text-black outline-none transition-shadow focus:shadow-[3px_3px_0px_black]";

  return (
    <div className="min-h-screen bg-[#f3efe5] text-black">

      <div className="mx-auto max-w-[1500px] px-4 py-4 sm:px-6 lg:px-8">

        {/* STICKY HEADER */}
        <header className="sticky top-0 z-50 -mx-4 mb-6 flex flex-wrap items-center justify-between gap-3 border-b-2 border-black bg-[#f3efe5]/95 px-4 py-3 shadow-sm backdrop-blur-sm sm:-mx-6 sm:px-6 lg:-mx-8 lg:px-8">

          <div>
            <h1 className="text-2xl font-black tracking-tight">
              RA<span className="text-[#f05a36]">.</span>PREDICT
            </h1>

            <p className="text-xs font-medium text-gray-600">
              Rheumatoid Arthritis Classification System
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">

            <div className="hidden border-2 border-black bg-white px-3 py-2 text-xs font-black sm:block">
              ANN · 6 → 9 → 4 → 1
            </div>

            <div className="border-2 border-black bg-[#c8f169] px-3 py-2 text-[10px] font-black shadow-[3px_3px_0px_black]">
              RESEARCH PROTOTYPE
            </div>

          </div>
        </header>

        {/* MAIN DASHBOARD */}
        <main className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[1.15fr_0.85fr]">

          {/* LEFT COLUMN */}
          <section className="min-w-0 space-y-5">

            {/* PATIENT INFORMATION CARD */}
            <div className="border-2 border-black bg-white p-4 shadow-[5px_5px_0px_black] sm:p-5">

              {/* MOVED INSIDE THE CARD TO ALIGN BOTH TOP EDGES */}
              <div className="mb-5 flex flex-wrap items-end justify-between gap-2">

                <div>
                  <p className="text-[10px] font-black uppercase tracking-[0.15em] text-gray-500">
                    AI Prediction
                  </p>

                  <h2 className="mt-1 text-2xl font-black tracking-tight">
                    Patient Assessment
                  </h2>
                </div>

                <span className="text-xs font-semibold text-gray-500">
                  Six model features
                </span>

              </div>

              <SectionTitle
                title="Patient Information"
                description="Enter the patient attributes below."
              />

              <form onSubmit={handleSubmit}>

                <div className="grid grid-cols-1 gap-x-4 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">

                  {fields.map((field) => (
                    <div key={field.name} className="min-w-0">

                      <label
                        htmlFor={field.name}
                        className="mb-1.5 block text-xs font-black"
                      >
                        {field.label}

                        {field.required ? (
                          <span className="ml-1 text-[#f05a36]">
                            *
                          </span>
                        ) : (
                          <span className="ml-1 font-normal text-gray-500">
                            (Optional)
                          </span>
                        )}
                      </label>

                      {field.type === "select" ? (

                        <select
                          id={field.name}
                          name={field.name}
                          required
                          value={formData[field.name]}
                          onChange={handleChange}
                          className={inputStyle}
                        >
                          <option value="">Select gender</option>
                          <option value="Male">Male</option>
                          <option value="Female">Female</option>
                        </select>

                      ) : (

                        <input
                          id={field.name}
                          name={field.name}
                          type="number"
                          min={field.min}
                          max={field.max}
                          step="any"
                          required={field.required}
                          value={formData[field.name]}
                          onChange={handleChange}
                          placeholder={field.placeholder}
                          className={inputStyle}
                        />

                      )}

                    </div>
                  ))}

                </div>

                <p className="mt-3 text-[10px] text-gray-500">
                  Blank biomarker values are handled by the model's
                  median imputation pipeline.
                </p>

                <div className="mt-5 flex flex-wrap gap-3">

                  <button
                    type="submit"
                    disabled={loading}
                    className="border-2 border-black bg-[#f05a36] px-6 py-2.5 text-xs font-black shadow-[3px_3px_0px_black] transition-all hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {loading ? "PROCESSING..." : "PREDICT →"}
                  </button>

                  <button
                    type="button"
                    onClick={handleReset}
                    disabled={loading}
                    className="border-2 border-black bg-white px-6 py-2.5 text-xs font-black shadow-[3px_3px_0px_black] transition-all hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none disabled:opacity-50"
                  >
                    RESET
                  </button>

                </div>
              </form>
            </div>

            {/* LOADING */}
            {loading && (
              <div className="border-2 border-black bg-[#f8d66d] p-4 text-center text-sm font-black">
                PROCESSING PATIENT DATA...
              </div>
            )}

            {/* ERROR */}
            {error && (
              <div className="border-2 border-black bg-[#ffb4a2] p-4 shadow-[3px_3px_0px_black]">
                <p className="text-sm font-black">
                  PREDICTION ERROR
                </p>

                <p className="mt-1 text-xs font-medium">
                  {error}
                </p>
              </div>
            )}

            {/* PREDICTION RESULT */}
            {result && (
              <div className="border-2 border-black bg-[#c8f169] p-5 shadow-[5px_5px_0px_black]">

                <div className="flex flex-wrap items-start justify-between gap-3">

                  <div>
                    <p className="text-[10px] font-black uppercase tracking-[0.15em]">
                      ANN Prediction Result
                    </p>

                    <h3 className="mt-2 text-4xl font-black tracking-tight">
                      {result.predicted_class}
                    </h3>
                  </div>

                  <span className="border-2 border-black bg-white px-3 py-2 text-xs font-black">
                    THRESHOLD {result.classification_threshold}
                  </span>

                </div>

                <div className="mt-5 grid grid-cols-2 gap-3">

                  <div className="border-2 border-black bg-white p-3">
                    <p className="text-[10px] font-black uppercase">
                      RA Probability
                    </p>

                    <p className="mt-1 text-3xl font-black">
                      {(result.ra_probability * 100).toFixed(2)}%
                    </p>
                  </div>

                  <div className="border-2 border-black bg-white p-3">
                    <p className="text-[10px] font-black uppercase">
                      Non-RA Probability
                    </p>

                    <p className="mt-1 text-3xl font-black">
                      {(result.non_ra_probability * 100).toFixed(2)}%
                    </p>
                  </div>

                </div>

                <div className="mt-4 border-2 border-black bg-white p-3">
                  <p className="text-xs font-semibold leading-relaxed">
                    {result.warning}
                  </p>
                </div>

              </div>
            )}

          </section>

          {/* RIGHT COLUMN */}
          <aside className="min-w-0 space-y-5">

            {/* MODEL ARCHITECTURE CARD */}
            <section className="border-2 border-black bg-[#c8f169] p-4 shadow-[4px_4px_0px_black]">

              <p className="text-[10px] font-black uppercase tracking-wider">
                Model Architecture
              </p>

              <h3 className="mt-1 text-lg font-black">
                Artificial Neural Network
              </h3>

              <div className="mt-4 grid grid-cols-4 gap-2">

                {["6", "9", "4", "1"].map((value, index) => (
                  <div key={index} className="text-center">

                    <div className="flex h-12 items-center justify-center border-2 border-black bg-white text-xl font-black shadow-[2px_2px_0px_black]">
                      {value}
                    </div>

                    <p className="mt-2 text-[9px] font-black">
                      {["INPUT", "HIDDEN", "HIDDEN", "OUTPUT"][index]}
                    </p>

                  </div>
                ))}

              </div>
            </section>

            {/* MODEL PERFORMANCE */}
            <section className="border-2 border-black bg-white p-4 shadow-[5px_5px_0px_black] sm:p-5">

              <div className="flex flex-wrap items-center justify-between gap-2">

                <div>
                  <p className="text-[10px] font-black uppercase tracking-[0.15em] text-gray-500">
                    Model Evaluation
                  </p>

                  <h3 className="mt-1 text-xl font-black">
                    Performance
                  </h3>
                </div>

                <span className="border-2 border-black bg-[#f8d66d] px-2 py-1 text-[9px] font-black">
                  TEST SET · 2,417
                </span>

              </div>

              <div className="mt-4 grid grid-cols-2 gap-3">

                {metrics.map((metric) => (
                  <MetricCard
                    key={metric.label}
                    label={metric.label}
                    value={metric.value}
                  />
                ))}

              </div>

              <p className="mt-4 text-[10px] leading-relaxed text-gray-500">
                Metrics are calculated on the untouched test dataset.
                They are model evaluation scores, not an individual
                patient's probability of having RA.
              </p>

            </section>

            {/* CONFUSION MATRIX */}
            <section className="border-2 border-black bg-white p-4 shadow-[4px_4px_0px_black] sm:p-5">

              <SectionTitle
                title="Confusion Matrix"
                description="Actual versus predicted classification."
              />

              <div className="overflow-x-auto">
                <div className="min-w-[320px]">

                  <p className="mb-2 text-center text-[9px] font-black uppercase tracking-wider">
                    Predicted
                  </p>

                  <div className="grid grid-cols-[85px_1fr_1fr] gap-1.5 text-center">

                    <div />

                    <div className="bg-gray-100 p-2 text-[10px] font-black">
                      Non-RA
                    </div>

                    <div className="bg-gray-100 p-2 text-[10px] font-black">
                      RA
                    </div>

                    <div className="flex items-center justify-center bg-gray-100 p-2 text-[9px] font-black">
                      ACTUAL Non-RA
                    </div>

                    <div className="border-2 border-black bg-[#c8f169] p-3">
                      <p className="text-xl font-black">1,705</p>
                      <p className="mt-1 text-[9px] font-bold">TN</p>
                    </div>

                    <div className="border-2 border-black bg-[#ffb4a2] p-3">
                      <p className="text-xl font-black">142</p>
                      <p className="mt-1 text-[9px] font-bold">FP</p>
                    </div>

                    <div className="flex items-center justify-center bg-gray-100 p-2 text-[9px] font-black">
                      ACTUAL RA
                    </div>

                    <div className="border-2 border-black bg-[#ffb4a2] p-3">
                      <p className="text-xl font-black">70</p>
                      <p className="mt-1 text-[9px] font-bold">FN</p>
                    </div>

                    <div className="border-2 border-black bg-[#c8f169] p-3">
                      <p className="text-xl font-black">500</p>
                      <p className="mt-1 text-[9px] font-bold">TP</p>
                    </div>

                  </div>
                </div>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-2 text-[10px] text-gray-600">
                <p><strong>TN:</strong> Correct Non-RA</p>
                <p><strong>TP:</strong> Correct RA</p>
                <p><strong>FP:</strong> Non-RA predicted RA</p>
                <p><strong>FN:</strong> RA predicted Non-RA</p>
              </div>

            </section>

            {/* DATASET DETAILS */}
            <details className="border-2 border-black bg-[#f8d66d] p-4">

              <summary className="cursor-pointer text-xs font-black">
                DATASET & METHODOLOGY
              </summary>

              <div className="mt-3 space-y-2 text-xs leading-relaxed">

                <p>
                  The dataset contains seven diagnostic categories.
                  The model classifies RA versus all other categories.
                </p>

                <p>
                  Non-RA does not necessarily mean healthy.
                </p>

                <p>
                  The model uses Age, Gender, ESR, CRP, RF and Anti-CCP.
                </p>

                <p>
                  Preprocessing includes median imputation and standard scaling.
                </p>

              </div>
            </details>

          </aside>

          {/* PREDICTION HISTORY */}
          <section className="min-w-0 border-2 border-black bg-white p-4 shadow-[5px_5px_0px_black] lg:col-span-2 sm:p-5">

            <div className="flex flex-wrap items-center justify-between gap-3">

              <div>
                <p className="text-[10px] font-black uppercase tracking-[0.15em] text-gray-500">
                  Recent Activity
                </p>

                <h3 className="mt-1 text-xl font-black">
                  Prediction History
                </h3>

                <p className="mt-1 text-xs text-gray-600">
                  Showing the last {history.length} of 10 predictions in this session.
                </p>
              </div>

              <button
                type="button"
                onClick={handleClearHistory}
                disabled={history.length === 0}
                className="border-2 border-black bg-white px-3 py-2 text-[10px] font-black shadow-[3px_3px_0px_black] transition-all hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none disabled:cursor-not-allowed disabled:opacity-40"
              >
                CLEAR HISTORY
              </button>

            </div>

            {history.length === 0 ? (

              <div className="mt-5 border-2 border-dashed border-gray-400 bg-[#f3efe5] p-6 text-center">

                <p className="text-sm font-black">
                  NO PREDICTIONS YET
                </p>

                <p className="mt-1 text-xs text-gray-500">
                  Complete a patient assessment to see its prediction here.
                </p>

              </div>

            ) : (

              <div className="mt-5 space-y-3">

                {history.map((entry, index) => (

                  <div
                    key={entry.id}
                    className="grid grid-cols-1 gap-3 border-2 border-black p-3 sm:grid-cols-[1fr_auto] sm:items-center"
                  >

                    <div className="min-w-0">

                      <div className="flex flex-wrap items-center gap-2">

                        <span className="bg-[#f8d66d] px-2 py-1 text-[9px] font-black">
                          #{history.length - index}
                        </span>

                        <span className="text-[10px] text-gray-500">
                          {entry.timestamp}
                        </span>

                      </div>

                      <p className="mt-2 break-words text-[10px] font-medium leading-relaxed text-gray-600">
                        {formatPatientSummary(entry.patient)}
                      </p>

                    </div>

                    <div className="flex items-center justify-between gap-4 border-t border-gray-300 pt-2 sm:border-l sm:border-t-0 sm:pl-4 sm:pt-0">

                      <div>
                        <p className="text-[9px] font-black uppercase text-gray-500">
                          Classification
                        </p>

                        <p className="text-lg font-black">
                          {entry.result.predicted_class}
                        </p>
                      </div>

                      <div className="text-right">
                        <p className="text-[9px] font-black uppercase text-gray-500">
                          RA probability
                        </p>

                        <p className="text-lg font-black">
                          {(entry.result.ra_probability * 100).toFixed(2)}%
                        </p>
                      </div>

                    </div>

                  </div>

                ))}

              </div>

            )}

          </section>

        </main>

        {/* FOOTER */}
        <footer className="mt-7 border-t-2 border-black py-4 text-center">

          <p className="text-[10px] font-bold text-gray-600">
            RA.PREDICT · EDUCATIONAL RESEARCH PROTOTYPE
          </p>

          <p className="mt-1 text-[10px] text-gray-500">
            Not intended for medical diagnosis or clinical decision-making.
          </p>

        </footer>

      </div>
    </div>
  );
}

export default App;
