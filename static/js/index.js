const toolFilter = document.querySelector('#tool-filter');
const demoTool = document.querySelector('#demo-tool');
const demoGroups = document.querySelectorAll('.demo-group');

function showSelectedTool() {
  for (const group of demoGroups) {
    const active = group.dataset.tool === demoTool.value;
    group.hidden = !active;

    for (const video of group.querySelectorAll('video')) {
      if (active) {
        video.preload = 'metadata';
      } else if (!video.paused) {
        video.pause();
      }
    }
  }
}

toolFilter.hidden = false;
demoTool.addEventListener('change', showSelectedTool);
showSelectedTool();
