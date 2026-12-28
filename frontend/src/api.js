import axios from "axios";

const api = axios.create({ baseURL: "http://127.0.0.1:8000/api", timeout: 300000 });
export const getSummary = () => api.get("/summary").then(r => r.data);
export const getEda = () => api.get("/eda").then(r => r.data);
export const trainModels = () => api.post("/train").then(r => r.data);
export const getModels = () => api.get("/models").then(r => r.data);
export const getForecast = (model, horizon) =>
  api.post("/forecast", { model, horizon }).then(r => r.data);
export const getAnomalies = (contamination) =>
  api.post("/anomalies", { contamination }).then(r => r.data);
export const getActualPredicted = () => api.get("/actual-vs-predicted").then(r => r.data);
