const modelSelect = document.getElementById("model-select");
const inputFields = document.getElementById("input-fields");

modelSelect.addEventListener("change", function () {

    const selectedModel = modelSelect.value;

    inputFields.innerHTML = "";

    if (selectedModel === "linear") {

        inputFields.innerHTML = `
            <label>House Size (square metres)</label>
            <input type="number" id="house-size" placeholder="e.g. 120">
            
            <label>Number of Bedrooms</label>
            <input type="number" id="bedrooms" placeholder="e.g. 3">
        `;

    } 
    else if (selectedModel === "classification") {

        inputFields.innerHTML = `
            <label>Study Hours</label>
            <input type="number" id="study-hours" placeholder="e.g. 5">
            
            <label>Previous Exam Score</label>
            <input type="number" id="exam-score" placeholder="e.g. 75">
        `;

    } 
    else if (selectedModel === "neural") {

        inputFields.innerHTML = `
            <label>Feature 1</label>
            <input type="number" id="feature-1" placeholder="Enter value">

            <label>Feature 2</label>
            <input type="number" id="feature-2" placeholder="Enter value">
        `;

    }

});

const predictButton = document.getElementById("predict-btn");
const result = document.getElementById("result");

predictButton.addEventListener("click", async function () {
    const selectedModel = modelSelect.value;
    let inputData = { model: selectedModel };

    if (selectedModel === "linear") {
        inputData.house_size =
            Number(document.getElementById("house-size").value);

        inputData.bedrooms =
            Number(document.getElementById("bedrooms").value);
    }

    try {
        result.textContent = "Sending request...";

        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }
        
        result.textContent =
            `Predicted house price: ${Number(data.predicted_price).toLocaleString()}`;
    }
    catch (error) {
        result.textContent = error.message;
        console.error("Prediction error:", error);
    }
});
