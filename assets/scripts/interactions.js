/**
 * FarmSathi Pro – Frontend Client Interactions
 * Pure client-side UI enhancements without modifying or depending on Streamlit backend state.
 */

(function () {
  'use strict';

  function initInteractiveEnhancements() {
    // 1. Smooth scroll to prediction result cards when generated
    const resultCard = document.querySelector('.fs-result-card');
    if (resultCard && !resultCard.dataset.scrolled) {
      resultCard.dataset.scrolled = 'true';
      resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // 2. Add subtle interactive 3D tilt effect on hover for stat cards
    const statCards = document.querySelectorAll('.fs-stat-card:not([data-bound])');
    statCards.forEach((card) => {
      card.dataset.bound = 'true';
      card.addEventListener('mouseenter', () => {
        card.style.transition = 'transform 0.2s cubic-bezier(0.2, 0.8, 0.2, 1), box-shadow 0.2s ease';
      });
      card.addEventListener('mouseleave', () => {
        card.style.transform = 'translateY(0)';
      });
    });

    // 3. Highlight quick action cards on hover
    const actionCards = document.querySelectorAll('.fs-action-card:not([data-bound])');
    actionCards.forEach((card) => {
      card.dataset.bound = 'true';
      card.addEventListener('mouseenter', () => {
        card.style.borderColor = '#166534';
      });
      card.addEventListener('mouseleave', () => {
        card.style.borderColor = '#E5E7EB';
      });
    });
  }

  // Run on DOM content loaded and re-run upon DOM mutation (Streamlit reactive reruns)
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initInteractiveEnhancements);
  } else {
    initInteractiveEnhancements();
  }

  // Observe Streamlit dynamically injected content
  const observer = new MutationObserver(() => {
    initInteractiveEnhancements();
  });
  observer.observe(document.body, { childList: true, subtree: true });
})();
