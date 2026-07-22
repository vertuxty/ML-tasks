import requests
import time
import random
import os
import shutil
import csv
import pandas as pd
import re
import arff
import numpy as np
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler

from pathlib import Path
from lxml import html
from config import *

PREFIX = "https://book24.ru"
CATALOG = "/catalog/fiction-1592"
PAGE = "/page-"
PAGE_URL = PREFIX + CATALOG + PAGE
PAGES_COUNT = 45
VECTOR_LEN = 7

HEADER_TSV = [AUTHOR, PUBLISHER, SERISE, CHAPTER, ISBN, AGE, YEAR, PAGE_COUNT, COVER, PAGE_TYPE, WEIGHT, RATING, RATING_COUNTS, CRITIQUE, PURCHASE, PRICE, IMAGE]
numeric_types = [YEAR, PAGE_COUNT, RATING, RATING_COUNTS, CRITIQUE, PURCHASE, PRICE, ISBN, WEIGHT]
string_types = [AUTHOR, PUBLISHER, SERISE, AGE, COVER, PAGE_TYPE, IMAGE]

PROCESS = True
EMPTY_ELEMENT = None

IMAGE_DIR = Path("pics")
# DATA_RAW = Path("dataBook24_RAW_test.tsv")
# DATA_NOT_RAW = Path("dataBook24_test.tsv")
# ARFF_DATA_RAW = Path("dataBook24_RAW_test.arff")
# ARFF_DATA_NOT_RAW = Path("dataBook24_test.arff")
DATA_RAW = Path("dataBook24_RAW.tsv")
DATA_NOT_RAW = Path("dataBook24.tsv")
ARFF_DATA_RAW = Path("dataBook24_RAW.arff")
ARFF_DATA_NOT_RAW = Path("dataBook24.arff")
os.makedirs(IMAGE_DIR, exist_ok=True)

process_data = []
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.5845.140 Safari/537.36',
    'Accept-Encoding': 'gzip, deflate, br',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1',
    'DNT': '1',  # Do Not Track request
    'Referer': 'https://www.google.com/',  # Ссылка на предыдущую страницу (опционально)
    'Sec-Fetch-Dest': 'document',
    'Sec-Fetch-Mode': 'navigate',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
    'Sec-Fetch-Site': 'same-origin',
    'Sec-Fetch-User': '?1',
    'Pragma': 'no-cache',
    'Cache-Control': 'no-cache'
}
proxy = {
    "http" : "72.10.160.171:10095"
}

# Скачиваем странички с объектами
def crawle_pages():
    print("Качаю странички")
    page_list = []
    for page in range(1, PAGES_COUNT):
        print("Предзагрузка страницы: " + str(page))
        response = requests.get(PAGE_URL + str(page) + "/", headers=headers, proxies=proxy)
        response.encoding = "utf-8"
        html_page = html.fromstring(response.content)
        page_list.append(html_page)
    return page_list    

# Скачиваем картинку.
def download_image(item):
    pictures = item.xpath('.//div[@class="product-detail-page__main-holder"]//div[@class="product-poster__main"]//picture[@class="product-poster__main-picture"]')
    if len(pictures) == 0:
        return EMPTY_ELEMENT
    picture = pictures[0].xpath('.//img')
    if len(picture) == 0:
        return EMPTY_ELEMENT
    url = picture[0].get('src')
    download_img = requests.get("https:" + url, headers=headers, stream=True) 
    if download_img.status_code == 200:
        name = os.path.basename(url)
        path = os.path.join(IMAGE_DIR, name)
        with open(path, 'wb') as file:
            shutil.copyfileobj(download_img.raw, file)
    else:
        return EMPTY_ELEMENT 
    return path
    
def link_to_item_page(item):
    return PREFIX + item.get('href')

# Методы для парсинга отдельных элементов страницы
def extract_info(item):
    return item.xpath('.//div[@id="product-characteristic"]//dl[@class="product-characteristic__list"]')

def extract_star_info(item):
    return item.xpath('.//div[@class="product-detail-page__title-holder"]')

# Парсим по тексту (ищем элемент по имени)
def get_element_by_text(item, mem):
    l = item.xpath('.//div[@class="product-characteristic__item"]')
    for elem in l:
        it = elem.xpath('.//span[@class="product-characteristic__label"]/text()')[0]
        if mem not in it:
            continue
        return elem
    return None

# Парсим данные при разных условия (содержат ссылку, кнопку, текст)
def reform_data_with_link(item):
    if item is not None:
        res = item.xpath('.//dd[@class="product-characteristic__value"]//a')
        if len(res) == 0:
            return reform_data_with_text(item)
        return res[0].xpath('./text()')[0].strip()
    return EMPTY_ELEMENT

def reform_data_with_button(item):
    if item is not None:
        return item.xpath('.//button[@type="button"]/text()')[0].strip()
    return EMPTY_ELEMENT

def reform_data_with_text(item):
    if item is not None:
        return item.xpath('.//dd[@class="product-characteristic__value"]/text()')[0].strip()
    return EMPTY_ELEMENT

# Получаем атрибут если содержит ссылку
def get_linked_atrr(item, name):
    st = reform_data_with_link(get_element_by_text(item, name))
    if st != EMPTY_ELEMENT:
        st = "'{}'".format(st).strip()
    return st

# Если содержит текст
def get_text_atrr(item, name):
    st = reform_data_with_text(get_element_by_text(item, name))
    if st != EMPTY_ELEMENT:
        st = "'{}'".format(st).strip()
    return st

# Получение данных.
def get_author(item):
    return get_linked_atrr(item, AUTHOR_ITEM)
    
def get_chapter(item):
    return get_linked_atrr(item, CHAPTER_ITEM)

def get_isbn(item):
    isbn = reform_data_with_button(get_element_by_text(item, ISBN_ITEM))
    if isbn != EMPTY_ELEMENT:
        return int(isbn.strip().replace("-", ""))
    return isbn

def get_publisher(item):
    return get_linked_atrr(item, PUBLISHER_ITEM)

def get_age(item):
    atrr = reform_data_with_text(get_element_by_text(item, AGE_ITEM))
    if atrr == EMPTY_ELEMENT:
        return atrr
    return atrr.strip()

def get_year(item):
    year = reform_data_with_text(get_element_by_text(item, YEAR_ITEM))
    if year == EMPTY_ELEMENT:
        return EMPTY_ELEMENT
    return int(year.strip())
    
def get_page_count(item):
    count = reform_data_with_text(get_element_by_text(item, PAGE_COUNT_ITEM))
    if count == EMPTY_ELEMENT:
        return EMPTY_ELEMENT
    return int(count.strip())

def get_cover(item):
    return get_text_atrr(item, COVER_ITEM)
    
def get_page_type(item):
    return get_text_atrr(item, PAGE_TYPE_ITEM)

def get_series(item):
    return get_linked_atrr(item, SERISE_ITEM)

def get_weight(item):
    st = reform_data_with_text(get_element_by_text(item, WEIGHT_ITEM))
    if st != EMPTY_ELEMENT:
        st = float(st.strip().replace(" кг", "").strip())
    return st
    
def get_rating_one_info(info):
    rating, counts = EMPTY_ELEMENT, EMPTY_ELEMENT
    rt = info.xpath('.//div[@itemprop="aggregateRating"]//span[@class="rating-widget__main-text"]/text()')
    if len(rt) != 0:
        rating = float(rt[0].strip().replace(",", "."))
    cnt = info.xpath('.//div[@itemprop="aggregateRating"]//span[@class="rating-widget__other-text"]/text()')
    if len(cnt) != 0:
        counts = cnt[0].strip().replace("(", "").replace(")", "")
        if counts[-1] == 'K':
            counts = int(counts[:len(counts) - 1] + '000')
        else:
            counts = int(counts)
    return rating, counts

def get_rewiews_count(info):
    rewiews_info = info.xpath('.//div[@id="tabs"]//span[@class="product-tabs__item-cnt"]/text()')
    if len(rewiews_info) == 0:
        return EMPTY_ELEMENT
    return int(rewiews_info[0].strip())

def get_buys_count(info):
    buys_info = info.xpath('.//div[@class="product-detail-page__more-information-inner"]//p[@class="product-detail-page__purchased-text"]/text()')
    if len(buys_info) == 0:
        return EMPTY_ELEMENT
    return int(re.findall(r'\d+', buys_info[0].strip())[0])

def get_price(item):
    side_info = item.xpath('.//div[@class="product-detail-page__sidebar-holder"]//div[@class="product-sidebar-price product-sidebar__price-holder"]//span[@class="app-price product-sidebar-price__price"]//meta[@itemprop="price"]')
    if len(side_info) == 0:
        return EMPTY_ELEMENT
    return int(side_info[0].get('content'))


# Парсим страницу книги.
def parse_item(item):
    item_holder = item.xpath('.//div[@class="product-card__image-holder"]//a')
    if len(item_holder) == 0:
        return
    
    item_holder = item_holder[0]
    link = link_to_item_page(item_holder)     
    print("Парсим: " + link)
    response = requests.get(link, headers=headers, proxies=proxy)
    if response.status_code == 200:
        html_item = html.fromstring(response.content.decode('utf-8'))
        image_path = download_image(html_item)
        info = extract_info(html_item)
        if len(info) == 0:
            return
        
        info = info[0]
        author = get_author(info)
        publisher = get_publisher(info)
        series = get_series(info)
        chapter = get_chapter(info)
        isbn = get_isbn(info)
        age_bound = get_age(info)
        publish_year = get_year(info)
        pages = get_page_count(info)
        cover = get_cover(info)
        page_type = get_page_type(info)
        star_info = extract_star_info(html_item)
        weight = get_weight(info)
        rating_one, rewiews_one, buys_count = EMPTY_ELEMENT, EMPTY_ELEMENT, EMPTY_ELEMENT
        
        if len(star_info) != 0:
            star_info = star_info[0]
            rating_one, rewiews_one = get_rating_one_info(star_info)
            buys_count = get_buys_count(star_info)
            
        rewiews_count = get_rewiews_count(html_item)
        price = get_price(html_item)
        
        process_data.append([author, publisher, series, chapter, isbn, age_bound, publish_year, pages, cover, page_type, weight, rating_one, rewiews_one, rewiews_count, buys_count, price, image_path])

# Запуск программы. Грузим страницы, парсим каждую. Далее записываем данные (сырые) и потом обрабатываем. 
def run():
    print("hey")
    pages_html = crawle_pages()
    
    for i in range(len(pages_html)):
        page_html = pages_html[i]
        print("Подгружаю страницу:", i + 1)
        items_xpath = page_html.xpath('.//div[@class="catalog__product-list-holder"]//div[(contains(@class, "product-list") and contains(@class, "catalog__product-list"))]')
        if len(items_xpath) == 0:
            continue
        items = items_xpath[0].xpath('.//div[@class="product-list__item"]')
        for item in items:
            parse_item(item)
    
    data_frame = create_data_frame(process_data)
    
    write_tsv(data_frame, DATA_RAW)
    write_arff(data_frame, ARFF_DATA_RAW)
    
    data_frame = normalize(encoding(data_frame))
    
    write_tsv(data_frame, DATA_NOT_RAW)
    write_arff(data_frame, ARFF_DATA_NOT_RAW)

def create_data_frame(data):
    return pd.DataFrame(data, columns=HEADER_TSV)

def write_tsv(data, file):
    data.to_csv(file, sep='\t', index=False, encoding='utf-8')

# Преобразование наших данных - заполнение пропусков, нормализация числовых, one-hot-encoding для категориальных которых мало уникальных.
# Сопоставление вектора чисел для категориальных, если много уникальных.
# Указываю тип наших данных.
def encoding(df):
    for num in numeric_types:
        df[num].fillna(df[num].median(), inplace=True)
    for category in [AUTHOR, SERISE, CHAPTER, PUBLISHER, AGE, COVER, PAGE_TYPE, IMAGE]:
        df[category].fillna(df[category].mode()[0],  inplace=True)
    
    df = one_hot_encoding(df, [AGE, COVER, PAGE_TYPE, PUBLISHER])
    
    for col in [SERISE, AUTHOR]:
        unique_col = df[col].unique()
        random_vector = {item: np.random.dirichlet(np.ones(VECTOR_LEN), size=1)[0] for item in unique_col}
        new_columns = [(col + '_vector_' + str(i)) for i in range(0, VECTOR_LEN)]
        df_v = pd.DataFrame([random_vector[item] for item in df[col]], columns=new_columns)
        df = pd.concat([df_v, df.drop(columns=[col])], axis=1)
    
    df[PAGE_COUNT] = pd.to_numeric(df[PAGE_COUNT])
    df[RATING] = pd.to_numeric(df[RATING])
    df[RATING_COUNTS] = pd.to_numeric(df[RATING_COUNTS])
    df[PRICE] = pd.to_numeric(df[PRICE])
    df[PURCHASE] = pd.to_numeric(df[PURCHASE])
    df[CRITIQUE] = pd.to_numeric(df[CRITIQUE])
    df[YEAR] = pd.to_numeric(df[YEAR])
    return df


def one_hot_encoding(df, columns):
    for col in columns:
        df[col] = df[col].astype('category')
    return pd.get_dummies(df, columns=columns, drop_first=True)

def normalize(df):
    scaler = MinMaxScaler()
    df[numeric_types] = scaler.fit_transform(df[numeric_types])
    return df
    
# Генерирую атрибуты для ARFF формата
def attributes_gen(data_frame):
    res = []
    for col in data_frame.columns:
        types = data_frame[col].dtype
        if pd.api.types.is_numeric_dtype(types):
            res.append((col, 'NUMERIC'))
        else:    
            res.append((col, 'STRING'))
    return res

# Запись в ARFF
def write_arff(data_frame, file):
    attributes = attributes_gen(data_frame)
    arff_data = data_frame.values.tolist()
    # print(arff_data)
    arff_dict = {
        'description': 'DS_books',
        'relation' : 'book_info',
        'attributes': attributes,
        'data': arff_data
    }
    with open(file, 'w', encoding='utf-8') as f:
        arff.dump(arff_dict, f)

if __name__ == '__main__':
    run()