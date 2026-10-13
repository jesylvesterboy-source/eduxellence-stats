/*! Eduxellence shared developer attribution + support contacts */
(function () {
  'use strict';

  var PHONE_DISPLAY = '+234 813 598 0311';
  var PHONE_TEL = '+2348135980311';
  var EMAIL = 'eduxellencesolutions@gmail.com';

  var CSS =
    '.edux-footer{background:#0B1829;color:rgba(255,255,255,.6);text-align:center;padding:2rem;font-size:.83rem}' +
    '.edux-credit{margin-top:1.25rem;padding-top:1.25rem;border-top:1px solid rgba(255,255,255,.1);text-align:center;font-size:.8rem;line-height:1.5}' +
    '.edux-credit-name{color:rgba(255,255,255,.7);margin:0}' +
    '.edux-credit-contact{display:flex;flex-wrap:wrap;justify-content:center;gap:0 1.5rem;margin:.25rem 0 0}' +
    '.edux-credit-contact a{display:inline-flex;align-items:center;min-height:44px;padding:0 .25rem;color:#0FC9A0;text-decoration:none;overflow-wrap:anywhere}' +
    '.edux-credit-contact a:hover{text-decoration:underline}' +
    '.edux-credit-contact a:focus-visible{outline:2px solid #0FC9A0;outline-offset:2px;border-radius:2px}' +
    '.edux-credit--light{border-top-color:rgba(15,23,42,.12)}' +
    '.edux-credit--light .edux-credit-name{color:#475569}' +
    '.edux-credit--light .edux-credit-contact a{color:#1E6BFF}' +
    '.edux-credit--light .edux-credit-contact a:focus-visible{outline-color:#1E6BFF}';

  function init() {
    if (document.getElementById('edux-credit')) return;

    var style = document.createElement('style');
    style.textContent = CSS;
    document.head.appendChild(style);

    var credit = document.createElement('div');
    credit.id = 'edux-credit';
    credit.className = 'edux-credit';
    credit.innerHTML =
      '<p class="edux-credit-name">Designed and Developed by Eduxellence Solutions Bright Horizon Ltd.</p>' +
      '<p class="edux-credit-contact">' +
      '<a href="tel:' + PHONE_TEL + '">Phone: ' + PHONE_DISPLAY + '</a>' +
      '<a href="mailto:' + EMAIL + '">Email: ' + EMAIL + '</a>' +
      '</p>';

    // 1) explicit slot (used on the login page), 2) existing footer, 3) create one
    var slot = document.getElementById('edux-footer-slot');
    if (slot) {
      if (slot.getAttribute('data-variant') === 'light') credit.className += ' edux-credit--light';
      slot.appendChild(credit);
      return;
    }
    var footer = document.querySelector('body > footer');
    if (!footer) {
      footer = document.createElement('footer');
      footer.className = 'edux-footer';
      document.body.appendChild(footer);
    }
    footer.appendChild(credit);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
