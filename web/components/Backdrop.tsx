/** Decorative page background: orbs, dot grid, vessel line-art and grain. Purely visual, behind all content. */
export default function Backdrop() {
  return (
    <div className="bgfx" aria-hidden="true">
      <i className="orb o1" /><i className="orb o2" /><i className="orb o3" />
      <i className="bg-grid" /><i className="bg-dots" />
      <svg className="bg-vessel" viewBox="0 0 900 700" fill="none" stroke="currentColor" strokeLinecap="round">
        <g strokeWidth="2.4">
          <path d="M760 250 C690 230 640 170 560 150 C500 135 440 150 380 120 C330 95 280 100 220 70" />
          <path d="M760 250 C700 290 650 330 590 350 C520 372 470 340 400 370 C340 395 290 440 210 450" />
          <path d="M760 250 C790 190 800 130 770 60 C760 35 745 20 735 0" />
          <path d="M760 250 C800 310 830 380 810 470 C800 520 770 560 740 610" />
        </g>
        <g strokeWidth="1.6">
          <path d="M560 150 C560 110 585 80 600 40" /><path d="M440 150 C450 190 430 220 450 260" />
          <path d="M380 120 C370 80 340 60 310 20" /><path d="M590 350 C600 400 570 440 580 490" />
          <path d="M470 340 C480 300 520 280 540 240" /><path d="M400 370 C390 420 340 440 330 500" />
          <path d="M810 470 C760 480 720 500 690 540" /><path d="M770 60 C720 70 690 50 650 70" />
        </g>
        <g strokeWidth="1">
          <path d="M600 40 C620 30 640 36 660 20" /><path d="M450 260 C430 290 440 320 420 340" />
          <path d="M310 20 C280 30 250 20 230 40" /><path d="M580 490 C560 520 580 550 560 580" />
          <path d="M330 500 C300 520 300 560 270 580" /><path d="M540 240 C560 230 590 240 610 225" />
        </g>
        <circle cx="760" cy="250" r="46" strokeWidth="1.4" /><circle cx="760" cy="250" r="22" strokeWidth="1" />
      </svg>
      <i className="bg-grain" />
    </div>
  );
}
