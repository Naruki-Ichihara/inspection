// @ts-check
// Documentation site of the inspection package. The API reference under docs/api/ is
// generated from the docstrings by scripts/gen_api.py (run by `npm run gen-api`, and before
// `npm start` / `npm run build`); do not edit it by hand.

import {themes as prismThemes} from 'prism-react-renderer';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const BASE_URL = '/inspection/';

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'inspection',
  tagline: 'Inspection tools for X-ray CT volumes of fibre-reinforced composites',
  favicon: 'img/inspection-logo-c-tight.svg',

  future: {
    v4: true,
  },

  url: 'https://naruki-ichihara.github.io',
  baseUrl: BASE_URL,
  organizationName: 'Naruki-Ichihara',
  projectName: 'inspection',

  onBrokenLinks: 'throw',

  // .md files are CommonMark (the generated API pages contain braces and angle
  // brackets that MDX would try to evaluate); .mdx files are MDX.
  markdown: {
    format: 'detect',
  },

  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },

  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {
          routeBasePath: '/',
          sidebarPath: './sidebars.js',
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
        },
        blog: false,
        theme: {
          // KaTeX's stylesheet from the installed package, so it always matches the renderer
          customCss: ['./src/css/custom.css', './node_modules/katex/dist/katex.min.css'],
        },
      }),
    ],
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      colorMode: {
        respectPrefersColorScheme: true,
      },
      navbar: {
        title: 'inspection',
        logo: {
          alt: 'inspection',
          src: 'img/inspection-logo-c-black-tight.svg',
          srcDark: 'img/inspection-logo-c-white-tight.svg',
        },
        items: [
          {type: 'docSidebar', sidebarId: 'guides', position: 'left', label: 'Guides'},
          {type: 'docSidebar', sidebarId: 'gui', position: 'left', label: 'GUI'},
          {type: 'docSidebar', sidebarId: 'api', position: 'left', label: 'API reference'},
          {
            href: 'https://github.com/Naruki-Ichihara/inspection',
            label: 'GitHub',
            position: 'right',
          },
        ],
      },
      footer: {
        style: 'dark',
        links: [
          {
            title: 'Image analysis',
            items: [
              {label: 'Reading and writing', to: '/guides/io'},
              {label: 'Orientation', to: '/guides/orientation'},
              {label: 'Binarisation', to: '/guides/segmentation'},
            ],
          },
          {
            title: 'Composites',
            items: [
              {label: 'Elastic properties', to: '/guides/elastic'},
              {label: 'Materials', to: '/guides/materials'},
              {label: 'Shear law', to: '/guides/shear-law'},
              {label: 'Compressive strength', to: '/guides/compressive-strength'},
              {label: 'Kink initiation', to: '/guides/kinking'},
            ],
          },
          {
            title: 'Reference',
            items: [
              {label: 'Coordinate system', to: '/coordinates'},
              {label: 'API reference', to: '/api/inspection-io'},
              {label: 'GitHub', href: 'https://github.com/Naruki-Ichihara/inspection'},
              {label: 'Issues', href: 'https://github.com/Naruki-Ichihara/inspection/issues'},
            ],
          },
        ],
        // logo and name side by side (the footer is dark in both colour modes: white logo)
        copyright:
          `<a class="footer-brand" href="${BASE_URL}">` +
          `<img src="${BASE_URL}img/inspection-logo-c-white-tight.svg" alt="" width="36" height="36"/>` +
          `<span>inspection</span></a>` +
          `<div>Copyright © ${new Date().getFullYear()} Naruki Ichihara. MIT License.</div>`,
      },
      prism: {
        theme: prismThemes.github,
        darkTheme: prismThemes.dracula,
        additionalLanguages: ['bash', 'yaml'],
      },
    }),
};

export default config;
