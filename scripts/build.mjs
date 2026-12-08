import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { build as bundle } from 'esbuild';

export const root = fileURLToPath(new URL('../',import.meta.url));
export const previewFile = new URL('../output/earth-longtake.html',import.meta.url);

export async function build({ output = null } = {}) {
  const [source,style,result] = await Promise.all([
    readFile(new URL('../index.html',import.meta.url),'utf8'),
    readFile(new URL('../src/styles.css',import.meta.url),'utf8'),
    bundle({ entryPoints: ['src/main.js'], absWorkingDir: root, bundle: true, write: false,
      format: 'iife', minify: true, legalComments: 'inline', target: ['chrome115','firefox116'] })
  ]);
  const html = source.replace('</head>',`<style>\n${style}\n</style></head>`)
    .replace('<script type="module" src="./src/main.js"></script>',
      () => `<script>\n${result.outputFiles[0].text.replaceAll('</script','<\\/script')}\n</script>`);
  if (output) {
    const outputPath = resolve(output);
    await mkdir(dirname(outputPath),{ recursive: true });
    await writeFile(outputPath,html);
  }
  return html;
}

if (process.argv[1] && fileURLToPath(import.meta.url).toLowerCase() === process.argv[1].toLowerCase()) {
  const { values } = parseArgs({ options: { output: { type: 'string' } } });
  const output = resolve(values.output ?? fileURLToPath(previewFile));
  await build({ output });
  console.log(output);
}
