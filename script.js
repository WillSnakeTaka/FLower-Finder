const FEATURE_KEYS = [
  "sepal_length",
  "sepal_width",
  "petal_length",
  "petal_width"
];

const K_NEIGHBORS = 5;

const form = document.getElementById("prediction-form");
const resultCard = document.getElementById("result-card");
const predictButton = document.getElementById("predict-button");
const rangeHints = document.querySelectorAll("[data-range-for]");

let modelState = null;

function parseCsv(text) {
  const [headerLine, ...rowLines] = text.trim().split(/\r?\n/);
  const headers = headerLine.split(",");

  return rowLines
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const values = line.split(",");
      const row = {};

      headers.forEach((header, index) => {
        row[header] = values[index];
      });

      FEATURE_KEYS.forEach((key) => {
        row[key] = Number.parseFloat(row[key]);
      });

      return row;
    });
}

function average(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function standardDeviation(values, mean) {
  const variance = values.reduce((sum, value) => {
    const delta = value - mean;
    return sum + delta * delta;
  }, 0) / values.length;

  return Math.sqrt(variance) || 1;
}

function normalizePoint(point, stats) {
  return FEATURE_KEYS.map((key) => (point[key] - stats[key].mean) / stats[key].std);
}

function euclideanDistance(a, b) {
  return Math.sqrt(
    a.reduce((sum, value, index) => {
      const delta = value - b[index];
      return sum + delta * delta;
    }, 0)
  );
}

function titleCaseSpecies(species) {
  return species.charAt(0).toUpperCase() + species.slice(1);
}

function formatFeatureLabel(featureName) {
  return featureName.replaceAll("_", " ");
}

function renderLoadingState(message) {
  resultCard.innerHTML = `<p class="result-state">${message}</p>`;
}

function renderErrorState(message) {
  resultCard.innerHTML = `
    <p class="prediction-species">Dataset unavailable</p>
    <p class="prediction-copy">${message}</p>
  `;
}

function renderValidationState(message) {
  resultCard.innerHTML = `
    <p class="prediction-species">Check your values</p>
    <p class="prediction-copy">${message}</p>
  `;
}

function renderPrediction(prediction) {
  const topNeighbors = prediction.neighbors
    .map((neighbor, index) => (
      `<li>${index + 1}. ${titleCaseSpecies(neighbor.species)} <strong>${neighbor.distance.toFixed(3)}</strong></li>`
    ))
    .join("");

  resultCard.innerHTML = `
    <p class="prediction-species">${titleCaseSpecies(prediction.species)}</p>
    <div class="prediction-tag">Confidence ${prediction.confidence}%</div>
    <p class="prediction-copy">
      This flower is closest to the <strong>${prediction.species}</strong> group based on
      normalized distance across all four measurements.
    </p>
    <p class="prediction-copy">Nearest neighbors:</p>
    <ol class="neighbor-list">${topNeighbors}</ol>
  `;
}

async function loadModelData() {
  renderLoadingState("Loading dataset...");
  predictButton.disabled = true;

  try {
    const response = await fetch("iris.csv");

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const csvText = await response.text();
    const rows = parseCsv(csvText);

    const stats = FEATURE_KEYS.reduce((accumulator, key) => {
      const values = rows.map((row) => row[key]);
      const mean = average(values);

      accumulator[key] = {
        mean,
        std: standardDeviation(values, mean)
      };

      return accumulator;
    }, {});

    const ranges = FEATURE_KEYS.reduce((accumulator, key) => {
      const values = rows.map((row) => row[key]);
      accumulator[key] = {
        min: Math.min(...values),
        max: Math.max(...values)
      };
      return accumulator;
    }, {});

    modelState = {
      rows: rows.map((row) => ({
        ...row,
        normalized: normalizePoint(row, stats)
      })),
      stats,
      ranges
    };

    applyInputRanges();
    predictButton.disabled = false;
    predictFromForm();
  } catch (error) {
    predictButton.disabled = true;
    renderErrorState(
      "The page could not load `iris.csv`. This will work on GitHub Pages or any local web server."
    );
    console.error(error);
  }
}

function runPrediction(input) {
  const normalizedInput = normalizePoint(input, modelState.stats);
  const neighbors = modelState.rows
    .map((row) => ({
      species: row.species,
      distance: euclideanDistance(normalizedInput, row.normalized)
    }))
    .sort((left, right) => left.distance - right.distance)
    .slice(0, K_NEIGHBORS);

  const voteCounts = neighbors.reduce((counts, neighbor) => {
    counts[neighbor.species] = (counts[neighbor.species] || 0) + 1;
    return counts;
  }, {});

  const species = Object.entries(voteCounts)
    .sort((left, right) => right[1] - left[1])[0][0];

  return {
    species,
    confidence: Math.round((voteCounts[species] / K_NEIGHBORS) * 100),
    neighbors
  };
}

function readFormInput() {
  const formData = new FormData(form);
  const input = {};

  FEATURE_KEYS.forEach((key) => {
    input[key] = Number.parseFloat(formData.get(key));
  });

  return input;
}

function applyInputRanges() {
  FEATURE_KEYS.forEach((key) => {
    const input = form.elements.namedItem(key);
    const range = modelState.ranges[key];

    input.min = String(range.min);
    input.max = String(range.max);
  });

  rangeHints.forEach((hint) => {
    const key = hint.dataset.rangeFor;
    const range = modelState.ranges[key];

    hint.textContent = `Allowed range: ${range.min.toFixed(1)} to ${range.max.toFixed(1)}`;
  });
}

function findRangeError(input) {
  return FEATURE_KEYS.find((key) => {
    const value = input[key];
    const range = modelState.ranges[key];
    return value < range.min || value > range.max;
  });
}

function predictFromForm() {
  if (!modelState) {
    return;
  }

  const input = readFormInput();
  const hasInvalidValue = FEATURE_KEYS.some((key) => !Number.isFinite(input[key]) || input[key] < 0);

  if (hasInvalidValue) {
    renderValidationState("Enter valid positive numbers for all four measurements.");
    return;
  }

  const outOfRangeFeature = findRangeError(input);

  if (outOfRangeFeature) {
    const range = modelState.ranges[outOfRangeFeature];
    renderValidationState(
      `${formatFeatureLabel(outOfRangeFeature)} must stay between ${range.min.toFixed(1)} and ${range.max.toFixed(1)} for this dataset.`
    );
    return;
  }

  renderPrediction(runPrediction(input));
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  predictFromForm();
});

loadModelData();
