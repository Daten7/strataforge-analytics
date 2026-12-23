/**
 * Renders the Terms & Conditions, User Rights & Responsibilities, Platform Commitments,
 * and Peer-Reviewed Research Citations from /api/governance.
 */
window.renderGovernanceView = function renderGovernanceView(container, gov) {
  if (!gov) {
    container.innerHTML = `<p>Unable to load governance policy.</p>`;
    return;
  }

  const sectionsHtml = (gov.sections || [])
    .map(
      (sec) => `
      <section class="legal-section">
        <div class="legal-section-head">
          <h2>${sec.title}</h2>
          <span class="badge badge-info">${sec.badge}</span>
        </div>
        <div class="legal-items-grid">
          ${sec.items
            .map(
              (item) => `
            <div class="legal-item">
              <h3>${item.heading}</h3>
              <p>${item.body}</p>
            </div>
          `
            )
            .join("")}
        </div>
      </section>
    `
    )
    .join("");

  const litRows = (gov.literature_references || [])
    .map(
      (ref) => `
      <tr>
        <td><strong>${ref.authors}</strong><br /><span style="color:var(--ink-muted)">${ref.venue}</span></td>
        <td>${ref.title}</td>
        <td>${ref.how_applied}</td>
      </tr>
    `
    )
    .join("");

  container.innerHTML = `
    <div class="verdict-banner is-ok">
      <strong>Governance Research Determination:</strong> ${gov.summary_verdict}
      <div style="margin-top:6px;font-size:12px;opacity:0.9;">Policy Effective Date: ${gov.last_updated} &middot; You can erase all of your uploaded datasets and results at any time using the <strong>Purge Data</strong> button in the header.</div>
    </div>

    ${sectionsHtml}

    <section class="legal-section">
      <div class="legal-section-head">
        <h2>5. Peer-Reviewed Literature &amp; Regulatory Grounding</h2>
        <span class="badge badge-pass">Evidence-Based Design</span>
      </div>
      <p style="font-size:13.5px;color:var(--ink-secondary);margin:0 0 14px;">
        This platform's architecture directly addresses documented failure modes in the data science community identified across ACM CHI, ACM FAT*, CSCW, MLSys, Patterns, Communications of the ACM, the EU AI Act, and NIST AI RMF.
      </p>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Source &amp; Venue</th>
              <th>Work / Framework</th>
              <th>How It Shapes This Platform</th>
            </tr>
          </thead>
          <tbody>${litRows}</tbody>
        </table>
      </div>
    </section>
  `;
};
