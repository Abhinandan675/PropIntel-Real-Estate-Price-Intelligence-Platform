const BASE_URL = 'http://localhost:8000/api';

async function request(path, options = {}) {
  const res = await fetch(`${BASE_URL}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  predict:      (data)    => request('/predict/', { method: 'POST', body: JSON.stringify(data) }),
  marketStats:  ()        => request('/market-stats/'),
  locations:    ()        => request('/locations/'),
  history:      ()        => request('/history/'),
  health:       ()        => request('/health/'),
};
