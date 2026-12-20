(() => {
  const widget = document.getElementById("gradient-step");
  if (!widget) return;

  const x = value => 28 + 44 * value;
  const y = loss => 158 - 14 * loss;
  widget.innerHTML = `
    <svg viewBox="0 0 320 184" role="img" aria-label="Loss curve for (x − 3) squared, starting at x = 1 with loss 4.">
      <text x="6" y="15">Loss</text>
      ${[0, 4, 9].map(loss => `
        <path class="grid" d="M28 ${y(loss)} H292" />
        <text x="16" y="${y(loss) + 4}" text-anchor="middle">${loss}</text>
      `).join("")}
      ${[0, 1, 2, 3, 4, 5, 6].map(value =>
        `<text x="${x(value)}" y="176" text-anchor="middle">${value}</text>`
      ).join("")}
      <text x="307" y="176">x</text>
      <path class="curve" d="M28 32 Q160 284 292 32" />
      <circle class="start" cx="72" cy="102" r="6" />
      <text class="start" x="57" y="106" text-anchor="end">Start</text>
      <g class="update">
        <line class="grid" stroke-dasharray="3 3" />
        <circle r="4.5" />
        <text y="-15" text-anchor="middle">Update</text>
      </g>
    </svg>
    <div class="controls">
      <label for="step-rate">Learning rate <strong aria-hidden="true"></strong></label>
      <input id="step-rate" type="range" min="0" max="1.25" step="0.05" value="0.25">
      <div class="limits" aria-hidden="true"><span>0</span><span>1.25</span></div>
      <output for="step-rate" aria-atomic="true"></output>
    </div>`;

  const slider = widget.querySelector("input");
  const point = widget.querySelector(".update");
  const output = widget.querySelector("output");

  function render() {
    const rate = slider.valueAsNumber;
    const next = 1 - rate * (-4);
    const loss = Number(((next - 3) ** 2).toFixed(2));
    widget.querySelector("strong").textContent = rate.toFixed(2);
    point.setAttribute("transform", `translate(${x(next)} ${y(loss)})`);
    point.querySelector("line").setAttribute("y2", y(0) - y(loss));
    point.querySelector("text").setAttribute("x", (3 - next) * 13);
    const change = loss === 4 ? "stays at 4" :
      `${loss < 4 ? "falls" : "rises"} from 4 to ${loss}`;
    output.innerHTML = `New x = 1 − ${rate.toFixed(2)} × (−4) = <b>${Number(next.toFixed(1))}</b>
      <span>Loss ${change}.</span>`;
  }

  slider.addEventListener("input", render);
  render();
})();
